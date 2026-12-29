@'
# Data Provenance

## 1. Public RL Prompt Dataset

- Dataset: openai/gsm8k
- Configuration: main
- Split: train
- Dataset URL: https://huggingface.co/datasets/openai/gsm8k
- License: MIT
- Revision: 740312add88f781978c0658806c59bc2815b9866
- Selected examples: 1,500
- Selection: First 1,500 valid integer-answer examples in source order
- Output: public_rl_prompts.jsonl
- SHA256: ef99ef031a63e4e553d30b684a6a60be9862835e590cf4b7d94aa12eba1af2cf
- Manifest: public_rl_manifest.json

## 2. Teacher-Generated CoT Dataset

- Teacher: qwen/qwen3-32b
- Provider: OpenRouter
- Student: Qwen/Qwen3-1.7B
- Source: teacher_source_filtered.jsonl
- Output: teacher_cot_filtered.jsonl
- Target: 2,480 examples
- Families: blood, direction, coding, scheduling, arith, calendar
- Difficulty: 1 and 2
- Maximum solution length: 500 student-tokenizer tokens
- Script: scripts/generate_teacher_cot.py
- API key: Read from OPENROUTER_API_KEY environment variable.

## 3. Reproducibility

- Teacher generation supports resuming.
- Examples are validated before being appended.
- API credentials must never be committed.
- Large JSONL datasets must be stored outside Git.
- Final counts must be verified before submission.

## 4. Training and Evaluation

- Base model: Qwen/Qwen3-1.7B
- SFT script: kit/train_sft.py
- Evaluation script: kit/evaluate.py
- Validation script: kit/validate.py
- Inference script: kit/solve.py
- Final model scores must be taken from actual evaluation results.
'@ | Set-Content ".\scripts\DATA_PROVENANCE.md" -Encoding utf8