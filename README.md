# Small Brain, Big Reasoning (`Inno---AI-thon`)

Final competition submission repository for **Small Brain, Big Reasoning** (Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH).

## Final Winning Submission Summary

- **Model:** `Soup 50/50` — exact rank-concatenated LoRA merge (`r=32, alpha=32`) on `Qwen/Qwen3-1.7B`
- **Inference:** Offline **vLLM Adaptive `2→3`** majority voting (`--mode 2-3`)
- **Exact Parameter Count:** `1,720,574,976` (limit: `2,000,000,000`)
- **Exact Adapter SHA-256 Hash:**
  - `weights/adapter/adapter_model.safetensors`: `1e2ce6c0985cbdde4e0600c0c46e54a769cef37c7df3296c6f863b60b77fdc95`
- **Base Model Shard SHA-256 (`Qwen/Qwen3-1.7B`):**
  - `model-00001-of-00002.safetensors`: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
  - `model-00002-of-00002.safetensors`: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`
- **Model Weights (External Dataset):** [https://www.kaggle.com/datasets/glitchederrurz/final-submission-innova-ai-thon](https://www.kaggle.com/datasets/glitchederrurz/final-submission-innova-ai-thon)
  - Expected local layout (not committed to git):
    - `weights/base/` — full `Qwen/Qwen3-1.7B` snapshot
    - `weights/adapter/` — `Soup 50/50` LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, tokenizer files)

## Final Headline Metrics

| Metric | Value |
|---|---:|
| **ProxyOBJ** (`seen^0.3 * harder^0.3 * unseen^0.4`) | **`0.4318`** |
| `seen` (6 families, d1–d2) | `0.4728` |
| `harder` (6 families, d3) | `0.3272` |
| `unseen` (`seating` + `series`, d1–d3) | `0.4960` |
| Empty answers (out of 1,000) | `6` |
| Validation (`kit/validate.py`) | `VALID` |
| Wall-clock time (1× Tesla T4) | `27.5 min` (well inside the 120-min RTX 4000 Ada cap) |

## Repository Structure

```text
.
├── kit/                      # Final offline inference, evaluation, and validation kit
│   ├── solve.py              # Offline vLLM Adaptive 2->3 inference (--mode 2-3 default)
│   ├── evaluate.py           # Official scorer (weighted geometric mean)
│   ├── validate.py           # Submission format validator
│   ├── requirements.txt      # Inference Python dependencies
│   └── train_sft.py          # Starter-kit baseline LoRA SFT script
├── scripts/                  # Custom training scripts
│   └── train_grpo.py         # GRPO / DAPO LoRA trainer (supports resume, KL beta, len bonus)
├── logs/                     # Lightweight training logs only (no weights/zips)
│   ├── sft_baseline_n8000/
│   ├── proxy_bd_sft_n1200/
│   ├── proxy_grpo_60steps/
│   ├── proxy_grpo_80s_len640_lr2e5/
│   └── proxy_grpo_stage2_60s/
├── .env.example              # Offline runtime environment template
├── EXPERIMENTS.md            # Verified 3-split proxy scoreboard & key technical findings
├── README.md                 # Submission overview, hashes, weights link, and judging commands
└── .gitignore                # Excludes weights, datasets, outputs, archives, secrets
```

No model weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.gguf`), archives (`*.zip`, `*.tar.gz`), datasets (`train.jsonl`, `dev.jsonl`), inference outputs (`out_*/`, `predictions.csv`, `generations.jsonl`), or secrets (`.env`, `kaggle.json`) are committed to this repository.

## Offline Judging & Validation Commands

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python kit/solve.py \
  --input dev_inputs.jsonl \
  --output-dir out_final \
  --weights-dir weights/ \
  --mode 2-3
python kit/validate.py out_final/predictions.csv dev_inputs.jsonl out_final/generations.jsonl
```

For reference, `.env.example` documents the full offline runtime configuration (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `CUDA_VISIBLE_DEVICES=0`, `SOFT_LIMIT_MIN=75`, `INFERENCE_MODE=2-3`, `BASE_MODEL=Qwen/Qwen3-1.7B`).

To score predictions against labelled `dev.jsonl`:

```bash
python kit/evaluate.py out_final/predictions.csv dev.jsonl --details
```

## Training Commands (Reproducibility)

See `logs/*/train_config.json` for exact recorded hyperparameters.

```bash
# 80-step proxy GRPO run (logs/proxy_grpo_80s_len640_lr2e5/)
python scripts/train_grpo.py \
  --kit-dir kit \
  --model Qwen/Qwen3-1.7B \
  --train proxy/proxy_train_6fam_d12.jsonl \
  --out runs/proxy_grpo_80s_len640_lr2e5 \
  --max-steps 80 --lr 2e-5 --rank 16 \
  --num-generations 8 --generation-batch-size 32 --max-comp-len 640 \
  --micro-bs 4 --grad-accum 4 --beta 0.0 --temperature 1.0 \
  --len-bonus 0.05 --len-target 350 \
  --upsample-families blood,direction,coding,scheduling --upsample-factor 2 --seed 101

# Stage 2 resumed GRPO run (logs/proxy_grpo_stage2_60s/)
python scripts/train_grpo.py \
  --kit-dir kit \
  --model Qwen/Qwen3-1.7B \
  --resume-adapter runs/proxy_grpo_80s_len640_lr2e5/adapter \
  --train proxy/proxy_train_stage2_d2w.jsonl \
  --out runs/proxy_grpo_stage2_60s \
  --max-steps 60 --lr 1e-5 --rank 16 \
  --num-generations 8 --generation-batch-size 32 --max-comp-len 640 \
  --micro-bs 4 --grad-accum 4 --beta 0.02 --temperature 0.95 \
  --len-bonus 0.15 --len-target 320 --seed 202
```

`Soup 50/50` (`r=32, alpha=32`) is formed by exact rank concatenation of the `proxy_grpo_80s_len640_lr2e5` and `proxy_grpo_stage2_60s` LoRA adapters and merged into the base weights in `float32` on CPU inside `kit/solve.py` prior to offline vLLM inference.

## Competition Rules Summary

- **Parameter cap:** `<= 2.0B` unique parameters (`1,720,574,976` used).
- **Offline inference:** 1× NVIDIA RTX 4000 Ada (20 GB), zero internet access, no external solvers/tools.
- **Runtime cap:** `120 min` total (`27.5 min` measured on a slower 1× Tesla T4).
- **Token cap:** First `1,024` generated tokens per call (`generations.jsonl` validated).
- **Answer format:** Extracted from last `ANSWER:` line, single line `<= 64` characters.
- **Metric:** Weighted geometric mean `seen^0.3 * harder^0.3 * unseen^0.4`.
