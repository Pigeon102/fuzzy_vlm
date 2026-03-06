from __future__ import annotations

from typing import Any, Dict

from .base import BaseChartExtractor


class OracleLikeExtractor(BaseChartExtractor):
    """A tiny fallback extractor for sanity checks.

    It does not read the image. It returns an empty chart structure so that
    the rest of the pipeline can still run end-to-end.
    """

    def extract(self, image: Any, question: str) -> Dict[str, Any]:
        return {
            "chart_type": "unknown",
            "title": None,
            "x_axis": None,
            "y_axis": None,
            "series": [],
            "extraction_confidence": 0.1,
            "source": "oracle_like_empty",
        }
