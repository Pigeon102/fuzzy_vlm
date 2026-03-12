"""
CHANGELOG – signature: 13th3_1h20_Nhut
──────────────────────────────────────────────────────────────────────
[solver.py]
  - Viết lại toàn bộ từ ~40 dòng (3 handler cơ bản) lên ~700 dòng với
    18 specialized solver handler.
  - Thêm các hàm helper: _format_number, _norm_text, _tokens,
    _split_entities_field, _average_conf, _safe_float, _series_rows,
    _series_items, _y_axis_mentions_percent, _entity_match_score,
    _match_item_for_entity, flatten_items.
  - Thêm semantic entity matching với token-overlap scoring (100 exact,
    30 partial contain, 8 per shared token).
  - Thêm _infer_rank_index_from_notes(): fallback cho trường hợp extractor
    gắn nhãn sai 'argmax' nhưng notes chứa pattern ordinal ('4th most
    popular') → tự động promote sang _solve_rank().
  - Thêm các solver handler:
      _solve_lookup, _solve_same_value, _solve_arg_extreme_value,
      _solve_rank, _solve_peak_x, _solve_sharpest_increase_x,
      _solve_leftmost_value, _solve_average, _solve_count_colors,
      _sum_for_entities, _solve_compare_sum, _solve_compare_extreme_sums,
      _solve_range_diff, _solve_count, _solve_difference.
  - Dispatch trong solve() mở rộng từ 3 lên 18 nhánh if/elif theo qtype.
  - Thêm try/except toàn cục trong solve() trả về error dict an toàn
    thay vì crash.
──────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from chartqa_fuzzy.fuzzy.membership import fuzzy_argmax, fuzzy_argmin, fuzzy_sum


_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_STOP_TOKENS = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "for",
    "is",
    "are",
    "was",
    "were",
    "value",
    "values",
    "bar",
    "bars",
    "chart",
    "graph",
    "people",
}


def _infer_rank_index_from_notes(chart_repr: Dict[str, Any]) -> int | None:
    notes = _norm_text(chart_repr.get("notes") if isinstance(chart_repr, dict) else "")
    if not notes:
        return None

    match = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+(?:most|highest|popular)\b", notes)
    if not match:
        return None

    rank_index = int(match.group(1))
    return rank_index if rank_index > 1 else None


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except Exception:
        return default


def _format_number(value: float) -> int | float:
    rounded = round(float(value), 6)
    if abs(rounded - round(rounded)) < 1e-6:
        return int(round(rounded))
    return rounded


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", text)).strip()


def _tokens(value: Any) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", _norm_text(value))
    return [tok for tok in tokens if tok and tok not in _STOP_TOKENS]


def _split_entities_field(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []
    parts = [part.strip() for part in text.split("|||") if part.strip()]
    return parts if parts else [text]


def _average_conf(items: List[Dict[str, Any]]) -> float:
    if not items:
        return 0.0
    return sum(_safe_float(item.get("conf"), 0.0) or 0.0 for item in items) / len(items)


def _entity_match_score(item: Dict[str, Any], entity: str) -> int:
    needle = _norm_text(entity)
    if not needle:
        return 0

    x_name = _norm_text(item.get("x"))
    series_name = _norm_text(item.get("series_name"))
    if needle == x_name or needle == series_name:
        return 100

    score = 0
    if x_name and (needle in x_name or x_name in needle):
        score += 30
    if series_name and (needle in series_name or series_name in needle):
        score += 20

    needle_tokens = set(_tokens(needle))
    x_tokens = set(_tokens(x_name))
    series_tokens = set(_tokens(series_name))
    score += len(needle_tokens & x_tokens) * 8
    score += len(needle_tokens & series_tokens) * 5
    return score


def _match_item_for_entity(items: List[Dict[str, Any]], entity: str) -> Dict[str, Any] | None:
    if not str(entity).strip():
        return None

    best_item: Dict[str, Any] | None = None
    best_key = (-1, -1.0, 0)
    for idx, item in enumerate(items):
        score = _entity_match_score(item, entity)
        if score <= 0:
            continue
        conf = _safe_float(item.get("conf"), 0.0) or 0.0
        key = (score, conf, -idx)
        if key > best_key:
            best_key = key
            best_item = item

    if best_item is not None:
        return best_item

    return None


def _series_rows(chart_repr: Dict[str, Any]) -> List[Dict[str, Any]]:
    series = chart_repr.get("series", []) if isinstance(chart_repr, dict) else []
    if not isinstance(series, list):
        return []
    return [row for row in series if isinstance(row, dict)]


def _series_items(series_row: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    sname = series_row.get("name")
    for item in series_row.get("items", []):
        if not isinstance(item, dict):
            continue
        y_value = _safe_float(item.get("y"), None)
        if y_value is None:
            continue
        merged = dict(item)
        merged["y"] = y_value
        merged["conf"] = _safe_float(merged.get("conf"), 0.0)
        merged.setdefault("series_name", sname)
        out.append(merged)
    return out


def _y_axis_mentions_percent(chart_repr: Dict[str, Any]) -> bool:
    axis = _norm_text(chart_repr.get("y_axis") if isinstance(chart_repr, dict) else "")
    notes = _norm_text(chart_repr.get("notes") if isinstance(chart_repr, dict) else "")
    return any(token in axis or token in notes for token in ["percent", "percentage", "%"])


def _solve_lookup(items: List[Dict[str, Any]], q_repr: Dict[str, Any], chart_repr: Dict[str, Any]) -> Dict[str, Any]:
    candidate_entities: List[str] = []
    for key in ("entity", "entity_a", "entity_b"):
        if key in q_repr and str(q_repr.get(key)).strip():
            candidate_entities.append(str(q_repr.get(key)).strip())

    for key in ("left_entities", "right_entities"):
        candidate_entities.extend(_split_entities_field(q_repr.get(key)))

    if isinstance(chart_repr, dict):
        entities = chart_repr.get("question_relevant_entities", [])
        if isinstance(entities, list):
            candidate_entities.extend(str(ent).strip() for ent in entities if str(ent).strip())

    seen = set()
    deduped: List[str] = []
    for entity in candidate_entities:
        norm = _norm_text(entity)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(entity)

    for entity in deduped:
        matched = _match_item_for_entity(items, entity)
        if matched is None:
            continue
        return {
            "answer": _format_number(_safe_float(matched.get("y"), 0.0) or 0.0),
            "confidence": _safe_float(matched.get("conf"), 0.0) or 0.0,
            "evidence": matched,
            "reason": f"Matched entity '{entity}' in extracted chart items.",
        }

    if len(items) == 1:
        only = items[0]
        return {
            "answer": _format_number(_safe_float(only.get("y"), 0.0) or 0.0),
            "confidence": _safe_float(only.get("conf"), 0.0) or 0.0,
            "evidence": only,
            "reason": "Single numeric item available.",
        }

    best = sorted(items, key=lambda row: _safe_float(row.get("conf"), 0.0) or 0.0, reverse=True)[0]
    return {
        "answer": _format_number(_safe_float(best.get("y"), 0.0) or 0.0),
        "confidence": _safe_float(best.get("conf"), 0.0) or 0.0,
        "evidence": best,
        "reason": "Lookup fallback used highest-confidence item.",
    }


def _solve_same_value(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    buckets: Dict[float, List[Dict[str, Any]]] = {}
    for item in items:
        key = round(_safe_float(item.get("y"), 0.0) or 0.0, 6)
        buckets.setdefault(key, []).append(item)

    repeated = [(len(group), value, group) for value, group in buckets.items() if len(group) >= 2]
    if not repeated:
        return _solve_lookup(items, {}, {})

    repeated.sort(key=lambda row: (row[0], row[2][0].get("conf", 0.0)), reverse=True)
    _, value, evidence = repeated[0]
    return {
        "answer": _format_number(value),
        "confidence": _average_conf(evidence),
        "evidence": evidence,
        "reason": "Selected repeated numeric value across segments.",
    }


def _solve_arg_extreme_value(items: List[Dict[str, Any]], pick_max: bool) -> Dict[str, Any]:
    winner = max(items, key=lambda row: row["y"]) if pick_max else min(items, key=lambda row: row["y"])
    label = "maximum" if pick_max else "minimum"
    return {
        "answer": _format_number(_safe_float(winner.get("y"), 0.0) or 0.0),
        "confidence": _safe_float(winner.get("conf"), 0.0) or 0.0,
        "evidence": winner,
        "reason": f"Returned numeric {label} value.",
    }


def _solve_rank(chart_repr: Dict[str, Any], items: List[Dict[str, Any]], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    rank_index = max(int(str(q_repr.get("rank_index", "1"))), 1)

    ranking_items: List[Dict[str, Any]] = []
    for series_row in _series_rows(chart_repr):
        series_name = _norm_text(series_row.get("name"))
        if any(token in series_name for token in ["net", "overall", "total"]):
            ranking_items.extend(_series_items(series_row))

    if not ranking_items:
        by_label: Dict[str, Dict[str, Any]] = {}
        for item in items:
            label = _norm_text(item.get("x"))
            if not label:
                continue
            current = by_label.get(label)
            if current is None or item["y"] > current["y"]:
                by_label[label] = item
        ranking_items = list(by_label.values()) if by_label else list(items)

    ranking_items = sorted(
        ranking_items,
        key=lambda row: (row["y"], _safe_float(row.get("conf"), 0.0) or 0.0),
        reverse=True,
    )
    if not ranking_items:
        return {
            "answer": None,
            "confidence": 0.0,
            "reason": "No items available for ranking.",
        }

    index = min(rank_index - 1, len(ranking_items) - 1)
    winner = ranking_items[index]
    return {
        "answer": str(winner.get("x")),
        "confidence": _safe_float(winner.get("conf"), 0.0) or 0.0,
        "evidence": winner,
        "reason": f"Returned rank {rank_index} item by descending value.",
    }


def _solve_peak_x(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    winner = max(items, key=lambda row: row["y"])
    return {
        "answer": str(winner.get("x")),
        "confidence": _safe_float(winner.get("conf"), 0.0) or 0.0,
        "evidence": winner,
        "reason": "Picked x-position at maximum y value.",
    }


def _solve_sharpest_increase_x(chart_repr: Dict[str, Any], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    best_delta: float | None = None
    best_pair: Dict[str, Any] | None = None

    for series_row in _series_rows(chart_repr):
        series_items = _series_items(series_row)
        for idx in range(1, len(series_items)):
            prev_item = series_items[idx - 1]
            curr_item = series_items[idx]
            delta = curr_item["y"] - prev_item["y"]
            if best_delta is None or delta > best_delta:
                best_delta = delta
                best_pair = {
                    "from": prev_item,
                    "to": curr_item,
                    "delta": delta,
                }

    if best_pair is None:
        return _solve_peak_x(items)

    return {
        "answer": str(best_pair["to"].get("x")),
        "confidence": (
            (_safe_float(best_pair["from"].get("conf"), 0.0) or 0.0)
            + (_safe_float(best_pair["to"].get("conf"), 0.0) or 0.0)
        )
        / 2.0,
        "evidence": best_pair,
        "reason": "Picked endpoint of largest positive consecutive increase.",
    }


def _solve_leftmost_value(chart_repr: Dict[str, Any], q_repr: Dict[str, Any], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    target_entity = str(q_repr.get("entity") or "").strip()
    rows = _series_rows(chart_repr)

    target_row: Dict[str, Any] | None = None
    if target_entity and rows:
        best_score = -1
        for row in rows:
            score = _entity_match_score({"x": row.get("name"), "series_name": row.get("name")}, target_entity)
            if score > best_score:
                best_score = score
                target_row = row

    if target_row is None and rows:
        target_row = rows[0]

    if target_row is not None:
        row_items = _series_items(target_row)
        if row_items:
            leftmost = row_items[0]
            return {
                "answer": _format_number(_safe_float(leftmost.get("y"), 0.0) or 0.0),
                "confidence": _safe_float(leftmost.get("conf"), 0.0) or 0.0,
                "evidence": leftmost,
                "reason": "Used first item in the matched series.",
            }

    return _solve_lookup(items, q_repr, chart_repr)


def _solve_average(items: List[Dict[str, Any]], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    values = [_safe_float(item.get("y"), None) for item in items]
    numeric_values = [value for value in values if value is not None]
    if not numeric_values:
        return {
            "answer": None,
            "confidence": 0.0,
            "reason": "No numeric values available for average.",
        }

    precision = int(str(q_repr.get("round_decimals", "1")))
    avg = sum(numeric_values) / len(numeric_values)
    return {
        "answer": _format_number(round(avg, precision)),
        "confidence": _average_conf(items),
        "evidence": {"values": numeric_values, "precision": precision},
        "reason": "Computed arithmetic mean of extracted values.",
    }


def _parse_count_token(token: str) -> int | None:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return _COUNT_WORDS.get(token)


def _solve_count_colors(chart_repr: Dict[str, Any]) -> Dict[str, Any]:
    notes = _norm_text(chart_repr.get("notes") if isinstance(chart_repr, dict) else "")
    match = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+colou?r", notes)
    if match:
        parsed = _parse_count_token(match.group(1))
        if parsed is not None:
            return {
                "answer": parsed,
                "confidence": _safe_float(chart_repr.get("extraction_confidence"), 0.0) or 0.0,
                "evidence": {"notes": chart_repr.get("notes", "")},
                "reason": "Parsed color count from extractor notes.",
            }

    rows = _series_rows(chart_repr)
    estimated = len(rows) if len(rows) > 1 else 1
    return {
        "answer": estimated,
        "confidence": _safe_float(chart_repr.get("extraction_confidence"), 0.0) or 0.0,
        "evidence": {"series_count": len(rows)},
        "reason": "Estimated color count from number of series.",
    }


def _sum_for_entities(items: List[Dict[str, Any]], entities: List[str]) -> tuple[float, List[Dict[str, Any]]]:
    total = 0.0
    evidence: List[Dict[str, Any]] = []
    used_keys = set()

    for entity in entities:
        matched = _match_item_for_entity(items, entity)
        if matched is None:
            continue
        key = (
            _norm_text(matched.get("x")),
            _norm_text(matched.get("series_name")),
            round(_safe_float(matched.get("y"), 0.0) or 0.0, 6),
        )
        if key in used_keys:
            continue
        used_keys.add(key)
        total += _safe_float(matched.get("y"), 0.0) or 0.0
        evidence.append({"entity": entity, "item": matched})

    return total, evidence


def _solve_compare_sum(items: List[Dict[str, Any]], q_repr: Dict[str, Any], chart_repr: Dict[str, Any]) -> Dict[str, Any]:
    left_entities = _split_entities_field(q_repr.get("left_entities"))
    right_entities = _split_entities_field(q_repr.get("right_entities"))

    if not left_entities and str(q_repr.get("entity_a") or "").strip():
        left_entities = [str(q_repr.get("entity_a"))]
    if not right_entities and str(q_repr.get("entity_b") or "").strip():
        right_entities = [str(q_repr.get("entity_b"))]

    if (not left_entities or not right_entities) and isinstance(chart_repr, dict):
        entities = chart_repr.get("question_relevant_entities", [])
        if isinstance(entities, list) and len(entities) >= 2:
            if not left_entities:
                left_entities = [str(entities[0])]
            if not right_entities:
                right_entities = [str(entities[1])]

    left_sum, left_evidence = _sum_for_entities(items, left_entities)
    right_sum, right_evidence = _sum_for_entities(items, right_entities)

    op = str(q_repr.get("comparison") or ">")
    verdict = left_sum > right_sum if op == ">" else left_sum < right_sum

    conf_items = [entry["item"] for entry in left_evidence + right_evidence if "item" in entry]
    return {
        "answer": "Yes" if verdict else "No",
        "confidence": _average_conf(conf_items),
        "evidence": {
            "left_sum": _format_number(left_sum),
            "right_sum": _format_number(right_sum),
            "left": left_evidence,
            "right": right_evidence,
            "comparison": op,
        },
        "reason": "Compared aggregated sums from matched entities.",
    }


def _solve_compare_extreme_sums(items: List[Dict[str, Any]], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    largest_n = max(int(str(q_repr.get("largest_n", "2"))), 1)
    smallest_n = max(int(str(q_repr.get("smallest_n", "2"))), 1)
    op = str(q_repr.get("comparison") or ">")

    sorted_desc = sorted(items, key=lambda row: row["y"], reverse=True)
    sorted_asc = sorted(items, key=lambda row: row["y"])

    largest_items = sorted_desc[:largest_n]
    smallest_items = sorted_asc[:smallest_n]

    largest_sum = sum(item["y"] for item in largest_items)
    smallest_sum = sum(item["y"] for item in smallest_items)
    verdict = largest_sum > smallest_sum if op == ">" else largest_sum < smallest_sum

    return {
        "answer": "Yes" if verdict else "No",
        "confidence": _average_conf(largest_items + smallest_items),
        "evidence": {
            "largest_n": largest_n,
            "smallest_n": smallest_n,
            "largest_sum": _format_number(largest_sum),
            "smallest_sum": _format_number(smallest_sum),
            "largest_items": largest_items,
            "smallest_items": smallest_items,
            "comparison": op,
        },
        "reason": "Compared sum of largest-n values with sum of smallest-n values.",
    }


def _solve_range_diff(chart_repr: Dict[str, Any], items: List[Dict[str, Any]], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    has_color_hint = bool(str(q_repr.get("color_hint") or "").strip())

    if has_color_hint:
        per_series: List[Dict[str, Any]] = []
        for row in _series_rows(chart_repr):
            series_items = _series_items(row)
            if len(series_items) < 2:
                continue
            ys = [item["y"] for item in series_items]
            diff = max(ys) - min(ys)
            per_series.append(
                {
                    "series_name": row.get("name"),
                    "diff": diff,
                    "items": series_items,
                }
            )

        if per_series:
            selected = sorted(per_series, key=lambda row: row["diff"])[0]
            return {
                "answer": _format_number(selected["diff"]),
                "confidence": _average_conf(selected["items"]),
                "evidence": selected,
                "reason": "Computed difference between max and min within a single series.",
            }

    ys_all = [item["y"] for item in items]
    diff_all = max(ys_all) - min(ys_all)
    return {
        "answer": _format_number(diff_all),
        "confidence": _average_conf(items),
        "evidence": {
            "max_item": max(items, key=lambda row: row["y"]),
            "min_item": min(items, key=lambda row: row["y"]),
        },
        "reason": "Computed difference between global maximum and minimum values.",
    }


def _solve_count(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_labels = []
    canonical_labels = []
    for item in items:
        label = str(item.get("x") or item.get("series_name") or "").strip()
        norm = _norm_text(label)
        if not norm:
            continue
        if norm in normalized_labels:
            continue
        normalized_labels.append(norm)
        canonical_labels.append(label)

    count_value = len(canonical_labels) if canonical_labels else len(items)
    avg_conf = (
        sum(_safe_float(item.get("conf"), 0.0) or 0.0 for item in items) / max(len(items), 1)
    )
    return {
        "answer": count_value,
        "confidence": avg_conf,
        "evidence": {
            "count_basis": "unique_labels" if canonical_labels else "all_items",
            "labels": canonical_labels,
        },
        "reason": "Computed count from extracted chart items.",
    }


def _solve_difference(items: List[Dict[str, Any]], q_repr: Dict[str, Any], chart_repr: Dict[str, Any]) -> Dict[str, Any]:
    entity_a = str(q_repr.get("entity_a") or "").strip()
    entity_b = str(q_repr.get("entity_b") or "").strip()

    if (not entity_a or not entity_b) and isinstance(chart_repr, dict):
        entities = chart_repr.get("question_relevant_entities", [])
        if isinstance(entities, list) and len(entities) >= 2:
            entity_a = entity_a or str(entities[0]).strip()
            entity_b = entity_b or str(entities[1]).strip()

    left_item = _match_item_for_entity(items, entity_a) if entity_a else None
    right_item = _match_item_for_entity(items, entity_b) if entity_b else None

    if left_item is None or right_item is None:
        if len(items) < 2:
            return {
                "answer": None,
                "confidence": 0.0,
                "reason": "Not enough items to compute difference.",
            }
        ranked = sorted(items, key=lambda row: _safe_float(row.get("conf"), 0.0) or 0.0, reverse=True)
        left_item, right_item = ranked[0], ranked[1]

    y_left = _safe_float(left_item.get("y"), 0.0) or 0.0
    y_right = _safe_float(right_item.get("y"), 0.0) or 0.0
    diff_value = round(abs(y_left - y_right), 6)

    if str(q_repr.get("output_scale") or "") == "ratio" and _y_axis_mentions_percent(chart_repr):
        diff_value = round(diff_value / 100.0, 6)

    confidence = (
        (_safe_float(left_item.get("conf"), 0.0) or 0.0)
        + (_safe_float(right_item.get("conf"), 0.0) or 0.0)
    ) / 2.0

    return {
        "answer": diff_value,
        "confidence": confidence,
        "evidence": {
            "left": left_item,
            "right": right_item,
        },
        "reason": "Computed absolute difference between two matched entities.",
    }


def flatten_items(chart_repr: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for series in _series_rows(chart_repr):
        items.extend(_series_items(series))
    return items


def solve(chart_repr: Dict[str, Any], q_repr: Dict[str, Any]) -> Dict[str, Any]:
    items = flatten_items(chart_repr)
    qtype = q_repr.get("question_type", "unknown") if isinstance(q_repr, dict) else "unknown"

    if not items:
        return {
            "answer": None,
            "confidence": 0.0,
            "reason": "No extracted data items available.",
        }

    try:
        if qtype == "lookup":
            return _solve_lookup(items, q_repr if isinstance(q_repr, dict) else {}, chart_repr)
        if qtype == "ratio":
            return _solve_lookup(items, q_repr if isinstance(q_repr, dict) else {}, chart_repr)
        if qtype == "same_value":
            return _solve_same_value(items)
        if qtype == "argmax_value":
            return _solve_arg_extreme_value(items, pick_max=True)
        if qtype == "argmin_value":
            return _solve_arg_extreme_value(items, pick_max=False)
        if qtype == "argmax":
            inferred_rank_index = _infer_rank_index_from_notes(chart_repr)
            if inferred_rank_index:
                return _solve_rank(chart_repr, items, {"rank_index": str(inferred_rank_index)})
            return fuzzy_argmax(items)
        if qtype == "argmin":
            return fuzzy_argmin(items)
        if qtype == "rank":
            return _solve_rank(chart_repr, items, q_repr if isinstance(q_repr, dict) else {})
        if qtype == "peak_x":
            return _solve_peak_x(items)
        if qtype == "sharpest_increase_x":
            return _solve_sharpest_increase_x(chart_repr, items)
        if qtype == "leftmost_value":
            return _solve_leftmost_value(chart_repr, q_repr if isinstance(q_repr, dict) else {}, items)
        if qtype == "average":
            return _solve_average(items, q_repr if isinstance(q_repr, dict) else {})
        if qtype == "count":
            return _solve_count(items)
        if qtype == "count_colors":
            return _solve_count_colors(chart_repr)
        if qtype == "difference":
            return _solve_difference(items, q_repr if isinstance(q_repr, dict) else {}, chart_repr)
        if qtype == "range_diff":
            return _solve_range_diff(chart_repr, items, q_repr if isinstance(q_repr, dict) else {})
        if qtype == "compare_sum":
            return _solve_compare_sum(items, q_repr if isinstance(q_repr, dict) else {}, chart_repr)
        if qtype == "compare_extreme_sums":
            return _solve_compare_extreme_sums(items, q_repr if isinstance(q_repr, dict) else {})
        if qtype == "sum":
            return fuzzy_sum(items)
    except Exception as err:
        return {
            "answer": None,
            "confidence": 0.0,
            "reason": f"Solver failed for question_type={qtype}: {err}",
        }

    # fallback: pick highest-confidence point
    best = sorted(items, key=lambda x: _safe_float(x.get("conf"), 0.0) or 0.0, reverse=True)[0]
    return {
        "answer": best.get("y"),
        "confidence": _safe_float(best.get("conf"), 0.0) or 0.0,
        "evidence": best,
        "reason": f"Fallback used for question_type={qtype}.",
    }
