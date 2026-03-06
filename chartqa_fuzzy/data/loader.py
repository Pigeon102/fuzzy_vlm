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
