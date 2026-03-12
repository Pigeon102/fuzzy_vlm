# ChartQA Fuzzy Pipeline (LLaVA-1.5-7B / Qwen-VL / Idefics2-8B)

Pipeline:

1. Load samples from `lmms-lab/ChartQA`
2. Use a core VLM extractor to convert chart image + question into structured JSON
3. Parse question type (`argmax`, `argmin`, `sum`, ...)
4. Run a simple fuzzy-aware solver over extracted chart items
5. Save predictions to JSONL

## Supported core models

This starter code is designed around:
- `llava-hf/llava-1.5-7b-hf`
- a Qwen-VL style checkpoint path that works with `AutoModelForVision2Seq`
- `HuggingFaceM4/idefics2-8b`

Because Qwen-VL checkpoints can differ by release, the safest usage is to pass your exact local or HF model path with `--model-name-or-path`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run with LLaVA-1.5-7B

```bash
python -m chartqa_fuzzy.main \
  --dataset lmms-lab/ChartQA \
  --split test \
  --limit 20 \
  --extractor llava \
  --model-name-or-path llava-hf/llava-1.5-7b-hf \
  --device cuda \
  --out outputs/llava_preds.jsonl
```

## Run with Qwen-VL

Replace the model path with your exact checkpoint, for example a local path or HF repo id:

```bash
python -m chartqa_fuzzy.main \
  --dataset lmms-lab/ChartQA \
  --split test \
  --limit 20 \
  --extractor qwen \
  --model-name-or-path /path/to/your/qwen-vl-checkpoint \
  --device cuda \
  --out outputs/qwen_preds.jsonl
```

## Run with Idefics2-8B

```bash
python -m chartqa_fuzzy.main \
  --dataset lmms-lab/ChartQA \
  --split test \
  --limit 20 \
  --extractor idefics2 \
  --model-name-or-path HuggingFaceM4/idefics2-8b \
  --device cuda \
  --out outputs/idefics2_preds.jsonl
```

## Notes

- This is a starter pipeline, not a finished benchmark system.
- The extractor prompt asks the VLM to emit a single JSON object.
- The current solver is intentionally small. It mainly supports a few question families so you can validate the extraction-to-fuzzy flow first.
- A strong next step is to add an evaluator and more question parsers (`difference`, `ratio`, `lookup`).

## Recommended next steps

- Add an oracle mode based on gold tables if available.
- Add type-specific solvers for bar / line / pie charts.
- Add confidence calibration for extracted numeric values.
- Log question-type-wise accuracy.