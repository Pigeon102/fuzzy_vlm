from __future__ import annotations

from typing import Any, Dict, List

from chartqa_fuzzy.fuzzy.membership import fuzzy_argmax, fuzzy_argmin, fuzzy_sum


def flatten_items(chart_repr: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for series in chart_repr.get("series", []):
        sname = series.get("name")
        for item in series.get("items", []):
            merged = dict(item)
            merged.setdefault("series_name", sname)
            items.append(merged)
    return items


def solve(chart_repr: Dict[str, Any], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    items = flatten_items(chart_repr)
    qtype = q_repr.get("question_type", "unknown")

    if not items:
        return {
            "answer": None,
            "confidence": 0.0,
            "reason": "No extracted data items available.",
        }

    if qtype == "argmax":
        return fuzzy_argmax(items)
    if qtype == "argmin":
        return fuzzy_argmin(items)
    if qtype == "sum":
        return fuzzy_sum(items)

    # fallback: pick highest-confidence point
    best = sorted(items, key=lambda x: float(x.get("conf", 0.0)), reverse=True)[0]
    return {
        "answer": best.get("y"),
        "confidence": float(best.get("conf", 0.0)),
        "evidence": best,
        "reason": f"Fallback used for question_type={qtype}.",
    }
