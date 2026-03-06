from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseChartExtractor(ABC):
    @abstractmethod
    def extract(self, image: Any, question: str) -> Dict[str, Any]:
        raise NotImplementedError
