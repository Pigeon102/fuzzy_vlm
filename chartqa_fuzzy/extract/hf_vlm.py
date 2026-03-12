"""
CHANGELOG – signature: 13th3_1h20_Nhut
──────────────────────────────────────────────────────────────────────
[hf_vlm.py]
  - Thêm hỗ trợ model Idefics2 (HuggingFaceM4/idefics2-8b) cùng với
    LLaVA và Qwen-VL.
  - Thêm _generate_idefics2() với prompt/format riêng cho Idefics2.
  - Cải thiện _extract_json(): multi-strategy parsing (direct → fenced
    blocks → substring {} → regex) kèm Python literal cleanup.
  - Thêm _fallback_chart_repr(): trả về chart repr rỗng an toàn
    (extraction_confidence=0.0) khi VLM output bị malformed.
  - Auto-detect model_family từ model_name_or_path nếu không truyền rõ.
──────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict

import torch
from PIL import Image
from transformers import AutoProcessor

from .base import BaseChartExtractor

JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
FENCED_JSON_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


PROMPT = """You are a chart parser. Read the chart image and the user question.
Return ONLY one valid JSON object with this schema:
{
  "chart_type": "bar|line|pie|scatter|table|unknown",
  "title": "... or null",
  "x_axis": "... or null",
  "y_axis": "... or null",
  "series": [
    {
      "name": "series name or null",
      "items": [
        {"x": "label", "y": number, "conf": number}
      ],
      "conf": number
    }
  ],
  "extraction_confidence": number,
  "question_relevant_entities": ["..."],
  "notes": "short note"
}
Use conf and extraction_confidence in [0,1].
If unsure, still return best-effort JSON.
Question: {question}
"""


@dataclass
class HFVLMConfig:
    model_name_or_path: str
    model_family: str = "auto"
    device: str = "cuda"
    max_new_tokens: int = 768
    torch_dtype: str = "auto"
    trust_remote_code: bool = True


class HFVLMChartExtractor(BaseChartExtractor):
    def __init__(self, config: HFVLMConfig):
        self.config = config
        self.model_name = config.model_name_or_path.lower()
        self.model_family = self._resolve_model_family(config.model_family)
        self.device = config.device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"

        self.processor = AutoProcessor.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
        )

        if config.torch_dtype == "auto":
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        else:
            dtype = getattr(torch, config.torch_dtype)

        if self.model_family == "llava":
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(
                config.model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=config.trust_remote_code,
            )
        elif self.model_family == "idefics2":
            try:
                from transformers import Idefics2ForConditionalGeneration
            except ImportError as err:
                raise ImportError(
                    "Idefics2 requires a transformers version exposing Idefics2ForConditionalGeneration."
                ) from err

            self.model = Idefics2ForConditionalGeneration.from_pretrained(
                config.model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=config.trust_remote_code,
            )
        else:
            # Qwen2.5-VL / Qwen3-VL style path via auto class
            try:
                from transformers import AutoModelForVision2Seq as _VisionModelClass
            except Exception:
                from transformers import AutoModelForImageTextToText as _VisionModelClass

            self.model = _VisionModelClass.from_pretrained(
                config.model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=config.trust_remote_code,
            )

        self.model.to(self.device)
        self.model.eval()

    def _resolve_model_family(self, requested_family: str) -> str:
        family = (requested_family or "auto").strip().lower()
        if family in {"llava", "qwen", "idefics2"}:
            return family

        if "llava" in self.model_name:
            return "llava"
        if "idefics2" in self.model_name:
            return "idefics2"
        return "qwen"

    @staticmethod
    def _build_prompt(question: str) -> str:
        return PROMPT.replace("{question}", str(question))

    def _fallback_chart_repr(self, error_message: str, raw_model_output: str = "") -> Dict[str, Any]:
        return {
            "chart_type": "unknown",
            "title": None,
            "x_axis": None,
            "y_axis": None,
            "series": [],
            "extraction_confidence": 0.0,
            "question_relevant_entities": [],
            "notes": f"Extractor fallback due to error: {error_message}",
            "raw_model_output": raw_model_output,
            "model_name_or_path": self.config.model_name_or_path,
        }

    def _to_pil(self, image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        if hasattr(image, "convert"):
            return image.convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image)!r}")

    def _extract_json(self, text: str) -> Dict[str, Any]:
        candidates = []

        raw = text.strip()
        if raw:
            candidates.append(raw)

        parts = re.split(r"\bassistant\b[:\s]*", raw, flags=re.IGNORECASE)
        if len(parts) > 1:
            tail = parts[-1].strip()
            if tail:
                candidates.insert(0, tail)

        for fenced in FENCED_JSON_PATTERN.findall(raw):
            fenced = fenced.strip()
            if fenced:
                candidates.insert(0, fenced)

        for candidate in candidates:
            # 1) direct parse
            try:
                return json.loads(candidate)
            except Exception:
                pass

            # 2) parse substring from first '{' to last '}'
            left = candidate.find("{")
            right = candidate.rfind("}")
            if left == -1 or right == -1 or right <= left:
                continue

            obj_text = candidate[left:right + 1]
            for maybe_json in (obj_text, re.sub(r",\s*([}\]])", r"\1", obj_text)):
                cleaned = maybe_json
                cleaned = re.sub(r"\bNone\b", "null", cleaned)
                cleaned = re.sub(r"\bTrue\b", "true", cleaned)
                cleaned = re.sub(r"\bFalse\b", "false", cleaned)
                cleaned = re.sub(r"\bNaN\b", "null", cleaned)
                try:
                    return json.loads(cleaned)
                except Exception:
                    continue

        match = JSON_PATTERN.search(raw)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass

        raise ValueError(f"Model output did not contain valid JSON. Output was: {raw[:500]}")

    def _generate_llava(self, image: Image.Image, question: str) -> str:
        prompt = "USER: <image>\n" + self._build_prompt(question) + "\nASSISTANT:"
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    def _generate_qwen(self, image: Image.Image, question: str) -> str:
        prompt_text = self._build_prompt(question)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        try:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = prompt_text

        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    def _generate_idefics2(self, image: Image.Image, question: str) -> str:
        prompt_text = self._build_prompt(question)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        try:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = prompt_text

        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)

        input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated_ids = output_ids[:, input_length:] if input_length else output_ids
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def extract(self, image: Any, question: str) -> Dict[str, Any]:
        generated = ""
        try:
            pil_image = self._to_pil(image)
            if self.model_family == "llava":
                generated = self._generate_llava(pil_image, question)
            elif self.model_family == "idefics2":
                generated = self._generate_idefics2(pil_image, question)
            else:
                generated = self._generate_qwen(pil_image, question)

            parsed = self._extract_json(generated)
            if not isinstance(parsed, dict):
                raise ValueError("Parsed output is not a JSON object.")

            parsed.setdefault("chart_type", "unknown")
            parsed.setdefault("title", None)
            parsed.setdefault("x_axis", None)
            parsed.setdefault("y_axis", None)
            parsed.setdefault("series", [])
            parsed.setdefault("extraction_confidence", 0.0)
            parsed.setdefault("question_relevant_entities", [])
            parsed.setdefault("notes", "")
        except Exception as err:
            parsed = self._fallback_chart_repr(str(err), generated)

        parsed["raw_model_output"] = generated or parsed.get("raw_model_output", "")
        parsed["model_name_or_path"] = self.config.model_name_or_path
        return parsed
