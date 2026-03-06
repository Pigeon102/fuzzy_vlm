from __future__ import annotations

from typing import Any, Dict, List


def fact_conf(item: Dict[str, Any]) -> float:
    try:
        return float(item.get("conf", 0.5))
    except Exception:
        return 0.5


def weighted_value(item: Dict[str, Any]) -> float:
    return float(item["y"]) * fact_conf(item)


def fuzzy_argmax(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = sorted(items, key=weighted_value, reverse=True)
    winner = scored[0]
    return {
        "answer": str(winner.get("x")),
        "confidence": fact_conf(winner),
        "evidence": winner,
    }


def fuzzy_argmin(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = sorted(items, key=lambda x: float(x["y"]) / max(fact_conf(x), 1e-6))
    winner = scored[0]
    return {
        "answer": str(winner.get("x")),
        "confidence": fact_conf(winner),
        "evidence": winner,
    }


def fuzzy_sum(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = sum(float(it["y"]) for it in items)
    conf = sum(fact_conf(it) for it in items) / max(len(items), 1)
    return {"answer": total, "confidence": conf, "evidence": items}
