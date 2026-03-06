from __future__ import annotations

import re
from typing import Dict


def parse_question(question: str) -> Dict[str, str]:
    q = question.lower().strip()
    if any(k in q for k in ["highest", "largest", "maximum", "most"]):
        return {"question_type": "argmax"}
    if any(k in q for k in ["lowest", "smallest", "minimum", "least"]):
        return {"question_type": "argmin"}
    if any(k in q for k in ["how many more", "difference", "more than", "less than"]):
        return {"question_type": "difference"}
    if any(k in q for k in ["total", "sum", "altogether"]):
        return {"question_type": "sum"}
    if any(k in q for k in ["ratio", "fraction", "percent", "percentage"]):
        return {"question_type": "ratio"}
    if re.search(r"what is the value|how much|what was", q):
        return {"question_type": "lookup"}
    return {"question_type": "unknown"}
