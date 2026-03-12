"""
CHANGELOG – signature: 13th3_1h20_Nhut
──────────────────────────────────────────────────────────────────────
[loader.py]
  - Thêm hàm iter_chartqa_samples_by_ids(): load và yield các sample
    theo danh sách sample ID cụ thể; validate toàn bộ ID tìm thấy
    trước khi yield.
  - Hỗ trợ --sample-ids-file workflow từ main.py để chạy eval có chọn lọc.
──────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class ChartQASample:
    sample_id: str
    image: Any
    image_path: Optional[str]
    question: str
    answer: str
    metadata: Dict[str, Any]


def _first_present(row: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def normalize_row(row: Dict[str, Any], idx: int) -> ChartQASample:
    image = _first_present(row, ["image", "img", "chart", "figure"])
    image_path = _first_present(row, ["image_path", "img_path", "path"])
    question = _first_present(row, ["question", "query", "text"], "")
    answer = _first_present(row, ["answer", "label", "answers"], "")
    sample_id = str(_first_present(row, ["id", "sample_id", "question_id"], idx))

    if isinstance(answer, list):
        answer = str(answer[0]) if answer else ""
    else:
        answer = str(answer)

    if not question:
        raise ValueError(f"Missing question in row {idx}: keys={list(row.keys())}")

    return ChartQASample(
        sample_id=sample_id,
        image=image,
        image_path=image_path,
        question=str(question),
        answer=answer,
        metadata={k: v for k, v in row.items() if k not in {"image", "img", "chart", "figure"}},
    )


def iter_chartqa_samples(dataset_name: str, split: str, limit: Optional[int] = None) -> Iterator[ChartQASample]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    count = 0
    for idx, row in enumerate(ds):
        yield normalize_row(dict(row), idx)
        count += 1
        if limit is not None and count >= limit:
            break


def iter_chartqa_samples_by_ids(
    dataset_name: str,
    split: str,
    sample_ids: List[str],
) -> Iterator[ChartQASample]:
    from datasets import load_dataset

    ordered_ids = [str(sample_id).strip() for sample_id in sample_ids if str(sample_id).strip()]
    if not ordered_ids:
        return

    required_set = set(ordered_ids)
    found_map: Dict[str, ChartQASample] = {}

    ds = load_dataset(dataset_name, split=split)
    for idx, row in enumerate(ds):
        sample = normalize_row(dict(row), idx)
        sample_id = str(sample.sample_id)
        if sample_id in required_set and sample_id not in found_map:
            found_map[sample_id] = sample
            if len(found_map) == len(required_set):
                break

    missing = [sample_id for sample_id in ordered_ids if sample_id not in found_map]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" ... (+{len(missing) - 10} more)"
        raise ValueError(
            f"Could not find {len(missing)} sample IDs in dataset split '{split}'. "
            f"Missing examples: {preview}{suffix}"
        )

    for sample_id in ordered_ids:
        yield found_map[sample_id]
