from __future__ import annotations

import argparse
from typing import Dict

from chartqa_fuzzy.data.loader import iter_chartqa_samples
from chartqa_fuzzy.extract.hf_vlm import HFVLMChartExtractor, HFVLMConfig
from chartqa_fuzzy.extract.oracle import OracleLikeExtractor
from chartqa_fuzzy.extract.question_parser import parse_question
from chartqa_fuzzy.reason.solver import solve
from chartqa_fuzzy.utils.io import save_jsonl


def build_extractor(name: str, model_name_or_path: str, device: str):
    if name == "oracle":
        return OracleLikeExtractor()
    if name in {"llava", "qwen", "hf_vlm"}:
        return HFVLMChartExtractor(HFVLMConfig(model_name_or_path=model_name_or_path, device=device))
    raise ValueError(f"Unsupported extractor: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="lmms-lab/ChartQA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--extractor", choices=["oracle", "llava", "qwen", "hf_vlm"], default="oracle")
    parser.add_argument("--model-name-or-path", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="outputs/preds.jsonl")
    args = parser.parse_args()

    extractor = build_extractor(args.extractor, args.model_name_or_path, args.device)

    for sample in iter_chartqa_samples(args.dataset, args.split, args.limit):
        chart_repr: Dict = extractor.extract(sample.image if sample.image is not None else sample.image_path, sample.question)
        q_repr = parse_question(sample.question)
        pred = solve(chart_repr, q_repr)
        record = {
            "sample_id": sample.sample_id,
            "question": sample.question,
            "gold_answer": sample.answer,
            "q_repr": q_repr,
            "chart_repr": chart_repr,
            "prediction": pred,
        }
        save_jsonl(args.out, record)
        print(f"[{sample.sample_id}] pred={pred['answer']} gold={sample.answer}")


if __name__ == "__main__":
    main()
