"""
CHANGELOG – signature: 13th3_1h20_Nhut
──────────────────────────────────────────────────────────────────────
[main.py]
  - Thêm tqdm progress bar cho vòng lặp dự đoán (hiện total/speed/ETA).
  - Thêm đo latency cho từng bước: extraction_ms, parsing_ms, solving_ms,
    total_ms; lưu vào JSONL output và hiện inline qua tqdm.write().
  - Thêm CLI flag --append-output (mặc định overwrite output file khi chạy
    mới để tránh lẫn record cũ).
  - Thêm Path.unlink() xoá file output cũ ở đầu run nếu không có flag.
  - Thêm try/except bao quanh pipeline (extract → parse → solve) để tránh
    crash toàn bộ run khi gặp lỗi từng sample.
  - Hỗ trợ --sample-ids-file để chạy trên tập sample cụ thể qua
    iter_chartqa_samples_by_ids().
  - Lưu trường latencies vào mỗi record trong JSONL.
──────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

from tqdm import tqdm

from chartqa_fuzzy.data.loader import iter_chartqa_samples, iter_chartqa_samples_by_ids
from chartqa_fuzzy.extract.hf_vlm import HFVLMChartExtractor, HFVLMConfig
from chartqa_fuzzy.extract.oracle import OracleLikeExtractor
from chartqa_fuzzy.extract.question_parser import parse_question
from chartqa_fuzzy.reason.solver import solve
from chartqa_fuzzy.utils.io import save_jsonl


def build_extractor(name: str, model_name_or_path: str, device: str):
    if name == "oracle":
        return OracleLikeExtractor()
    if name in {"llava", "qwen", "idefics2", "hf_vlm"}:
        resolved_model_path = model_name_or_path
        if name == "idefics2" and (
            not resolved_model_path or resolved_model_path == "llava-hf/llava-1.5-7b-hf"
        ):
            resolved_model_path = "HuggingFaceM4/idefics2-8b"

        return HFVLMChartExtractor(
            HFVLMConfig(
                model_name_or_path=resolved_model_path,
                model_family=name,
                device=device,
            )
        )
    raise ValueError(f"Unsupported extractor: {name}")


def _empty_chart_repr(reason: str) -> Dict:
    return {
        "chart_type": "unknown",
        "title": None,
        "x_axis": None,
        "y_axis": None,
        "series": [],
        "extraction_confidence": 0.0,
        "question_relevant_entities": [],
        "notes": reason,
    }


def _parse_id_from_json_obj(obj) -> list[str]:
    if isinstance(obj, dict):
        for key in ("id", "sample_id", "question_id", "questionId"):
            if key in obj and obj[key] is not None and str(obj[key]).strip() != "":
                return [str(obj[key]).strip()]
        return []

    if isinstance(obj, list):
        out = []
        for item in obj:
            out.extend(_parse_id_from_json_obj(item))
        return out

    if obj is None:
        return []
    text = str(obj).strip()
    return [text] if text else []


def load_sample_ids(sample_ids_file: str) -> list[str]:
    path = Path(sample_ids_file)
    if not path.exists():
        raise FileNotFoundError(f"sample_ids_file not found: {path}")

    sample_ids: list[str] = []
    with path.open("r", encoding="utf-8") as reader:
        for line_no, raw_line in enumerate(reader, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("{") or line.startswith("["):
                try:
                    parsed = json.loads(line)
                    sample_ids.extend(_parse_id_from_json_obj(parsed))
                    continue
                except json.JSONDecodeError:
                    # fall back to treat the line as raw id
                    pass

            sample_ids.append(line)

    sample_ids = [sample_id for sample_id in sample_ids if sample_id]
    if not sample_ids:
        raise ValueError(f"No sample IDs were loaded from file: {path}")

    return sample_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="lmms-lab/ChartQA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--sample-ids-file", default="", help="Optional file containing sample IDs (txt or JSONL with id/sample_id).")
    parser.add_argument("--extractor", choices=["oracle", "llava", "qwen", "idefics2", "hf_vlm"], default="oracle")
    parser.add_argument("--model-name-or-path", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="outputs/preds.jsonl")
    parser.add_argument(
        "--append-output",
        action="store_true",
        help="Append to existing output JSONL. By default, output file is overwritten at run start.",
    )
    args = parser.parse_args()

    extractor = build_extractor(args.extractor, args.model_name_or_path, args.device)

    out_path = Path(args.out)
    if out_path.exists() and not args.append_output:
        out_path.unlink()

    if args.sample_ids_file:
        sample_ids = load_sample_ids(args.sample_ids_file)
        sample_iter = iter_chartqa_samples_by_ids(args.dataset, args.split, sample_ids)
        total_samples = len(sample_ids)
    else:
        sample_iter = iter_chartqa_samples(args.dataset, args.split, args.limit)
        total_samples = args.limit

    for sample in tqdm(sample_iter, total=total_samples, desc="Predicting", unit="sample"):
        chart_repr: Dict = _empty_chart_repr("Not extracted yet")
        q_repr = {"question_type": "unknown"}
        pred: Dict = {
            "answer": None,
            "confidence": 0.0,
            "reason": "Not solved yet",
        }
        latencies = {
            "extraction_ms": 0.0,
            "parsing_ms": 0.0,
            "solving_ms": 0.0,
            "total_ms": 0.0,
        }

        try:
            t_start = time.time()
            
            # Extraction step
            t_extraction_start = time.time()
            chart_repr = extractor.extract(
                sample.image if sample.image is not None else sample.image_path,
                sample.question,
            )
            latencies["extraction_ms"] = round((time.time() - t_extraction_start) * 1000, 2)
            
            # Parsing step
            t_parsing_start = time.time()
            q_repr = parse_question(sample.question)
            latencies["parsing_ms"] = round((time.time() - t_parsing_start) * 1000, 2)
            
            # Solving step
            t_solving_start = time.time()
            pred = solve(chart_repr, q_repr)
            latencies["solving_ms"] = round((time.time() - t_solving_start) * 1000, 2)
            
            latencies["total_ms"] = round((time.time() - t_start) * 1000, 2)
            
            if not isinstance(pred, dict):
                pred = {"answer": pred, "confidence": 0.0, "reason": "Converted non-dict solver output."}
        except Exception as err:
            if not chart_repr:
                chart_repr = _empty_chart_repr(f"Pipeline error: {err}")
            pred = {
                "answer": None,
                "confidence": 0.0,
                "reason": f"Pipeline error: {err}",
            }

        record = {
            "sample_id": sample.sample_id,
            "question": sample.question,
            "gold_answer": sample.answer,
            "q_repr": q_repr,
            "chart_repr": chart_repr,
            "prediction": pred,
            "latencies": latencies,
        }
        save_jsonl(args.out, record)
        
        # Display latency info inline with tqdm
        latency_str = (
            f"extract={latencies['extraction_ms']:.0f}ms, "
            f"parse={latencies['parsing_ms']:.0f}ms, "
            f"solve={latencies['solving_ms']:.0f}ms, "
            f"total={latencies['total_ms']:.0f}ms"
        )
        tqdm.write(
            f"[{sample.sample_id}] pred={pred.get('answer')} gold={sample.answer} | {latency_str}"
        )


if __name__ == "__main__":
    main()
