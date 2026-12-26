# Small Brain, Big Reasoning (`Inno---AI-thon`)

Submission repository for **Small Brain, Big Reasoning** (Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH).

Base model: `Qwen/Qwen3-1.7B` (`1,720,574,976` unique parameters).

## Repository Structure

```text
.
├── kit/                      # Official starter-kit scripts (unmodified)
│   ├── evaluate.py           # Official scorer (weighted geometric mean)
│   ├── solve.py              # Offline inference script (submission format)
│   ├── train_sft.py          # Baseline LoRA SFT script
│   └── validate.py           # Output format validator
├── scripts/                  # Custom training and data-prep scripts
│   └── train_grpo.py         # GRPO / DAPO LoRA trainer (supports resume, len bonus, upsampling)
├── logs/                         # Lightweight training logs only (no weights/zips)
│   ├── sft_baseline_n8000/       # train_config.json, log_history.jsonl, run_summary.json
│   ├── proxy_bd_sft_n1200/       # train_config.json, log_history.jsonl, run_summary.json
│   ├── proxy_grpo_60steps/       # train_config.json, log_history.jsonl, run_summary.json
│   ├── proxy_grpo_80s_len640_lr2e5/  # train_config.json, log_history.jsonl, run_summary.json
│   └── proxy_grpo_stage2_60s/    # train_config.json, log_history.jsonl, run_summary.json
├── EXPERIMENTS.md            # Verified Full dev.jsonl & Local 3-Split Proxy scoreboard
├── README.md                 # Project overview, commands, and rules summary
└── .gitignore                # Excludes weights, datasets, outputs, archives, secrets
```

Weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `adapter/`, `weights/`, `runs/`, `ckpt/`), datasets (`train.jsonl`, `dev.jsonl`), inference outputs (`generations.jsonl`, `predictions.csv`), and archives (`*.zip`, `*.tar.gz`) are intentionally excluded from git.

## Setup & Commands

Attach or place the starter-kit datasets locally (not committed to git) under `data/` and model weights under `weights/` (`weights/base/` and optionally `weights/adapter/`).

### 1. Baseline LoRA SFT

```bash
python kit/train_sft.py \
  --model Qwen/Qwen3-1.7B \
  --train data/train.jsonl \
  --out runs/sft_baseline_n8000 \
  --n 8000 --epochs 1.0 --lr 2e-4 --rank 16 --max-len 1536 --micro-bs 4 --grad-accum 4
```

### 2. Proxy GRPO Training (commands recorded in `logs/*/train_config.json`)

```bash
# 60-step proxy GRPO run (logs/proxy_grpo_60steps/)
python scripts/train_grpo.py \
  --kit-dir kit \
  --model Qwen/Qwen3-1.7B \
  --train proxy/proxy_train_6fam_d12.jsonl \
  --out runs/proxy_grpo_60steps \
  --max-steps 60 --lr 1e-5 --rank 16 \
  --num-generations 8 --generation-batch-size 32 --max-comp-len 512 \
  --micro-bs 4 --grad-accum 4 --beta 0.0 --temperature 0.95 --seed 42

# 80-step proxy GRPO run with len640 & family upsampling (logs/proxy_grpo_80s_len640_lr2e5/)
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

### 3. Inference, Evaluation & Validation

```bash
# Run offline inference (weights/base and optional weights/adapter)
python kit/solve.py --input data/dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/

# Score predictions on labelled dev puzzles
python kit/evaluate.py out/predictions.csv data/dev.jsonl --details

# Validate submission output files before upload
python kit/validate.py out/predictions.csv data/dev_unlabeled.jsonl out/generations.jsonl
```

## Competition Rules Summary

> The official Problem Statement (PS) is binding. Summary below is from the starter kit docs and scripts.

- **Parameter cap:** `<= 2.0B` unique parameters total (`base + any unmerged adapter`; tied embeddings counted once via `sum(p.numel() for p in model.parameters())`).
- **Inference hardware & environment:** Organisers run `python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/` **offline** on **1× NVIDIA RTX 4000 Ada (20 GB)**. No solvers, parsers, external tools, or internet access at inference.
- **Runtime limit:** Whole run (including model loading) must finish within **120 minutes** (`solve.py` stops starting new batches at 110 minutes).
- **Token limit:** Only the first **1,024 generated tokens** per generation call are read (`generations.jsonl` enforces `0 <= n_tokens <= 1024`). Mean generated tokens per puzzle (summed over samples) is the first tie-breaker.
- **Answer format:** Extracted from the last `ANSWER:` line of the model output; must be a single line `<= 64` characters.
- **Scoring metric:** Macro-averaged accuracy per family within each split, combined via weighted geometric mean (with a `0.01` floor per split):

  $$\text{objective} = \text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$$

- **Submission artifacts:**
  - Weights (`base/` and optional `adapter/`) uploaded as a single versioned Kaggle Dataset or Hugging Face repo, with matching `n_params` and `weight_sha256` from `run_info.json`.
  - Code repo with training scripts, `solve.py`, `README.md`, and training logs (`train_config.json`, `log_history.jsonl`, `run_summary.json`).
  - Final inference outputs: `predictions.csv`, `generations.jsonl`, and `run_info.json`.
