"""
CHANGELOG – signature: 13th3_1h20_Nhut
──────────────────────────────────────────────────────────────────────
[question_parser.py]
  - Mở rộng parse_question() từ ~20 dòng (chỉ argmax/argmin/sum) lên
    ~100 dòng xử lý 15+ loại câu hỏi.
  - Thêm lookup tables: _COUNT_WORDS, _COLOR_WORDS, _ENTITY_PREFIXES.
  - Thêm các entity extraction helper:
      _clean_entity, _split_entities, _join_entities,
      _extract_rank_index (nhận dạng ordinal 'Nth'),
      _extract_color_hint,
      _extract_compare_sum (parse 'sum of X more than Y'),
      _extract_extreme_sum_compare (parse 'largest N vs smallest N'),
      _extract_entity_after_keyword,
      _extract_lookup_entity,
      _extract_difference_entities (parse 'between X and Y' / 'X vs Y').
  - parse_question() dispatch theo thứ tự ưu tiên:
      compare_extreme_sums → compare_sum → range_diff →
      sharpest_increase_x → peak_x → leftmost_value → average →
      same_value → rank → argmax/argmin → difference → count_colors →
      count → sum → ratio/lookup → unknown.
  - Thêm output_scale tagging ('ratio') khi phát hiện trục % trong câu.
──────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import re
from typing import Dict, List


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

_COLOR_WORDS = {
    "red",
    "green",
    "blue",
    "orange",
    "yellow",
    "purple",
    "black",
    "white",
    "gray",
    "grey",
    "pink",
    "brown",
}

_ENTITY_PREFIXES = [
    "the percents of ",
    "percents of ",
    "the percentage of ",
    "percentage of ",
    "the percent of ",
    "percent of ",
    "the value of ",
    "value of ",
    "the sum value of ",
    "sum value of ",
    "the sum of ",
    "sum of ",
    "the ",
    "a ",
    "an ",
]


def _clean_entity(entity: str) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", entity)).strip()
    lowered = cleaned.lower()
    changed = True
    while changed:
        changed = False
        for prefix in _ENTITY_PREFIXES:
            if lowered.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                lowered = cleaned.lower()
                changed = True
    return cleaned


def _split_entities(text: str) -> List[str]:
    entities: List[str] = []
    for raw in re.split(r"\s*(?:,| and | & )\s*", text, flags=re.IGNORECASE):
        cleaned = _clean_entity(raw)
        if cleaned:
            entities.append(cleaned)
    return entities


def _join_entities(entities: List[str]) -> str:
    return "|||".join(entities)


def _to_count(token: str) -> int | None:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return _COUNT_WORDS.get(token)


def _extract_rank_index(question: str) -> int | None:
    match = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", question, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _extract_color_hint(question: str) -> str:
    lowered = question.lower()
    for color in _COLOR_WORDS:
        if color in lowered:
            return color
    return ""


def _extract_compare_sum(question: str) -> Dict[str, str] | None:
    patterns = [
        (r"sum(?:\s+value)?\s+of\s+(.+?)\s+(?:more|greater|higher)\s+th(?:a|e)n\s+(.+?)(?:\?|$)", ">"),
        (r"sum(?:\s+value)?\s+of\s+(.+?)\s+(?:less|lower|smaller)\s+th(?:a|e)n\s+(.+?)(?:\?|$)", "<"),
    ]
    for pattern, op in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if not match:
            continue
        left_entities = _split_entities(match.group(1))
        right_entities = _split_entities(match.group(2))
        if not left_entities or not right_entities:
            continue
        return {
            "question_type": "compare_sum",
            "left_entities": _join_entities(left_entities),
            "right_entities": _join_entities(right_entities),
            "comparison": op,
        }
    return None


def _extract_extreme_sum_compare(question: str) -> Dict[str, str] | None:
    lowered = question.lower()
    if "sum" not in lowered or "largest" not in lowered or "smallest" not in lowered:
        return None

    largest_match = re.search(r"largest\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)", lowered)
    smallest_match = re.search(r"smallest\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)", lowered)
    if not largest_match or not smallest_match:
        return None

    largest_n = _to_count(largest_match.group(1))
    smallest_n = _to_count(smallest_match.group(1))
    if largest_n is None or smallest_n is None:
        return None

    if any(word in lowered for word in ["less than", "lower than", "smaller than"]):
        op = "<"
    else:
        op = ">"

    return {
        "question_type": "compare_extreme_sums",
        "largest_n": str(largest_n),
        "smallest_n": str(smallest_n),
        "comparison": op,
    }


def _extract_entity_after_keyword(question: str, keyword: str) -> str:
    pattern = rf"{keyword}\s+(.+?)(?:\?|$)"
    match = re.search(pattern, question, flags=re.IGNORECASE)
    if not match:
        return ""
    return _clean_entity(match.group(1))


def _extract_lookup_entity(question: str) -> str:
    patterns = [
        r"\bas\s+(.+?)(?:\?|$)",
        r"\bof\s+(.+?)(?:\?|$)",
        r"\bfor\s+(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if not match:
            continue
        entity = _clean_entity(match.group(1))
        if entity:
            return entity
    return ""


def _extract_difference_entities(question: str) -> List[str]:
    patterns = [
        r"how many more\s+(.+?)\s+than\s+(.+?)(?:\?|$)",
        r"between\s+(.+?)\s+and\s+(.+?)(?:\?|$)",
        r"difference\s+(?:in\s+value\s+)?(?:of|between)?\s*(.+?)\s+and\s+(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if not match:
            continue
        left = _clean_entity(match.group(1))
        right = _clean_entity(match.group(2))
        entities = [name for name in [left, right] if name]
        if len(entities) >= 2:
            return entities[:2]
    return []


def parse_question(question: str) -> Dict[str, str]:
    q = question.lower().strip()

    extreme_sum = _extract_extreme_sum_compare(question)
    if extreme_sum:
        return extreme_sum

    compare_sum = _extract_compare_sum(question)
    if compare_sum:
        return compare_sum

    if (
        "difference" in q
        and any(k in q for k in ["highest", "largest", "maximum", "most"])
        and any(k in q for k in ["lowest", "smallest", "minimum", "least"])
    ):
        parsed: Dict[str, str] = {"question_type": "range_diff"}
        color_hint = _extract_color_hint(question)
        if color_hint:
            parsed["color_hint"] = color_hint
        return parsed

    if any(k in q for k in ["sharpest increase", "steepest increase", "largest increase"]):
        return {"question_type": "sharpest_increase_x"}

    if "peak" in q and "when" in q:
        return {"question_type": "peak_x"}

    if any(k in q for k in ["leftmost", "lefmost", "left most"]):
        entity = _extract_entity_after_keyword(question, r"in")
        parsed = {"question_type": "leftmost_value"}
        if entity:
            parsed["entity"] = entity
        return parsed

    if any(k in q for k in ["average", "mean"]):
        parsed = {"question_type": "average"}
        rank_match = re.search(r"round to (\d+) decimal", q)
        if rank_match:
            parsed["round_decimals"] = rank_match.group(1)
        return parsed

    if any(k in q for k in ["same percentage", "same value", "equal percentage", "equal value"]):
        return {"question_type": "same_value"}

    if any(k in q for k in ["highest", "largest", "maximum", "most"]):
        rank_index = _extract_rank_index(question)
        if rank_index and rank_index > 1:
            return {"question_type": "rank", "rank_index": str(rank_index)}
        if any(k in q for k in ["value", "percent", "percentage"]):
            return {"question_type": "argmax_value"}
        return {"question_type": "argmax"}

    if any(k in q for k in ["lowest", "smallest", "minimum", "least"]):
        if any(k in q for k in ["value", "percent", "percentage"]):
            return {"question_type": "argmin_value"}
        return {"question_type": "argmin"}

    if any(k in q for k in ["how many more", "difference", "more than", "less than"]):
        output_scale = "ratio" if "how many more people" in q else ""
        entities = _extract_difference_entities(question)
        if entities:
            parsed = {"question_type": "difference", "entity_a": entities[0], "entity_b": entities[1]}
            if output_scale:
                parsed["output_scale"] = output_scale
            return parsed

        parsed = {"question_type": "difference"}
        if output_scale:
            parsed["output_scale"] = output_scale
        return parsed

    if "how many" in q and "color" in q:
        return {"question_type": "count_colors"}

    if (
        "how many" in q
        and not any(k in q for k in ["how many more", "more than", "less than", "difference"])
    ) or any(k in q for k in ["number of", "count of"]):
        return {"question_type": "count"}

    if any(k in q for k in ["total", "sum", "altogether"]):
        return {"question_type": "sum"}

    if any(k in q for k in ["ratio", "fraction", "percent", "percentage"]):
        parsed = {"question_type": "lookup"}
        entity = _extract_lookup_entity(question)
        if entity:
            parsed["entity"] = entity
        return parsed

    if re.search(r"what is the value|how much|what was", q):
        parsed = {"question_type": "lookup"}
        entity = _extract_lookup_entity(question)
        if entity:
            parsed["entity"] = entity
        return parsed

    return {"question_type": "unknown"}
