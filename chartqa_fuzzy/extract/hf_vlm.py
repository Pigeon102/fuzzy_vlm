from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from PIL import Image
from transformers import AutoProcessor

from .base import BaseChartExtractor

JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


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
    device: str = "cuda"
    max_new_tokens: int = 768
    torch_dtype: str = "auto"
    trust_remote_code: bool = True


class HFVLMChartExtractor(BaseChartExtractor):
    def __init__(self, config: HFVLMConfig):
        self.config = config
        self.model_name = config.model_name_or_path.lower()
        self.processor = AutoProcessor.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
        )

        dtype = torch.float16 if config.torch_dtype == "auto" else getattr(torch, config.torch_dtype)

        if "llava" in self.model_name:
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(
                config.model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=config.trust_remote_code,
            )
        else:
            # Qwen2.5-VL / Qwen3-VL style path via auto class
            from transformers import AutoModelForVision2Seq
            self.model = AutoModelForVision2Seq.from_pretrained(
                config.model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=config.trust_remote_code,
            )

        self.model.to(config.device)
        self.model.eval()

    def _to_pil(self, image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        if hasattr(image, "convert"):
            return image.convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image)!r}")

    def _extract_json(self, text: str) -> Dict[str, Any]:
        match = JSON_PATTERN.search(text)
        if not match:
            raise ValueError(f"Model output did not contain JSON. Output was: {text[:500]}")
        raw = match.group(0)
        return json.loads(raw)

    def _generate_llava(self, image: Image.Image, question: str) -> str:
        prompt = "USER: <image>\n" + PROMPT.format(question=question) + "\nASSISTANT:"
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.config.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    def _generate_qwen(self, image: Image.Image, question: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT.format(question=question)},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.config.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    def extract(self, image: Any, question: str) -> Dict[str, Any]:
        pil_image = self._to_pil(image)
        if "llava" in self.model_name:
            generated = self._generate_llava(pil_image, question)
        else:
            generated = self._generate_qwen(pil_image, question)
        parsed = self._extract_json(generated)
        parsed["raw_model_output"] = generated
        parsed["model_name_or_path"] = self.config.model_name_or_path
        return parsed
