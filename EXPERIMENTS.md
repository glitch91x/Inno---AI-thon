# Experiment Scoreboard

All scores below were verified locally by running `kit/evaluate.py` on the saved `predictions.csv` outputs from our Kaggle bundles against the starter-kit `data/dev.jsonl` (1,000 labelled puzzles: 8 families × 125 each).

## Official Starter-Kit Reference (Hidden-Test-Like Split)

Reported in the starter kit `README.md` for `Qwen/Qwen3-1.7B` (not directly comparable to `dev.jsonl` below because the hidden test includes unseen families):

| Run | Official Objective | Note |
|---|---:|---|
| Starter-kit Zero-shot | `0.245` | Provided reference |
| Starter-kit LoRA SFT | `0.213` | Fine-tuning on `train.jsonl` alone hurts unseen puzzle types |

## Full `dev.jsonl` Scoreboard (1,000 Puzzles, Single Split)

| Run | Dev Acc / Obj | Mean Gen Tokens | Answered | Inference Wall Time | GPUs | Training Logs |
|---|---:|---:|---:|---:|---|---|
| `zeroshot` (`Qwen/Qwen3-1.7B`) | **0.3630** | 359.77 | 1000/1000 | 2081.4 s | 2× Tesla T4 | — |
| `sft_baseline_n8000` (LoRA r=16, n=8000) | **0.5690** | 169.59 | 1000/1000 | 810.7 s | 2× Tesla T4 | `logs/sft_baseline_n8000/` |
| `proxy_grpo_60steps` (LoRA r=16, 60 steps) | **0.3780** | 345.18 | 1000/1000 | 1764.8 s | 2× Tesla T4 | `logs/proxy_grpo_60steps/` |

### Per-Family Accuracy on Full `dev.jsonl` (n = 125 per family)

| Family | `zeroshot` | `sft_baseline_n8000` | Δ vs ZS | `proxy_grpo_60steps` | Δ vs ZS |
|---|---:|---:|---:|---:|---:|
| `arith` | 89/125 (`0.712`) | 103/125 (`0.824`) | `+0.112` | 87/125 (`0.696`) | `-0.016` |
| `blood` | 28/125 (`0.224`) | 90/125 (`0.720`) | `+0.496` | 30/125 (`0.240`) | `+0.016` |
| `calendar` | 49/125 (`0.392`) | 54/125 (`0.432`) | `+0.040` | 54/125 (`0.432`) | `+0.040` |
| `coding` | 27/125 (`0.216`) | 45/125 (`0.360`) | `+0.144` | 26/125 (`0.208`) | `-0.008` |
| `direction` | 25/125 (`0.200`) | 88/125 (`0.704`) | `+0.504` | 24/125 (`0.192`) | `-0.008` |
| `scheduling` | 32/125 (`0.256`) | 49/125 (`0.392`) | `+0.136` | 42/125 (`0.336`) | `+0.080` |
| `seating` | 54/125 (`0.432`) | 51/125 (`0.408`) | `-0.024` | 49/125 (`0.392`) | `-0.040` |
| `series` | 59/125 (`0.472`) | 89/125 (`0.712`) | `+0.240` | 66/125 (`0.528`) | `+0.056` |
| **Macro Avg** | **0.3630** | **0.5690** | **`+0.2060`** | **0.3780** | **`+0.0150`** |

## Local 3-Split Proxy Scoreboard

Weighted geometric mean via `kit/evaluate.py`: `seen^0.3 * harder^0.3 * unseen^0.4`.

> **Split assumption to confirm:** `proxy_train_6fam_d12.jsonl` was not saved locally. Based on exact `0.000` d1/d2 deltas between `zeroshot` and `proxy_grpo_60steps` on `blood` and `direction`, the table below uses `seen` = 6 remaining families (`arith`, `calendar`, `coding`, `scheduling`, `seating`, `series`) at difficulty 1–2; `harder` = those 6 families at difficulty 3; `unseen` = `blood` and `direction` at difficulty 1–3. Note that `sft_baseline_n8000` was trained on all 8 families, so its `unseen` score is **in-distribution**, not truly unseen.

| Run | Proxy Objective | `seen` (6 fam, d1–2) | `harder` (6 fam, d3) | `unseen` (`blood`, `direction`, d1–3) |
|---|---:|---:|---:|---:|
| `zeroshot` | **0.3025** | 0.4823 | 0.3047 | 0.2120 |
| `sft_baseline_n8000` *(saw all 8 fams)* | **0.5585** | 0.6076 | 0.3713 | 0.7120 *(not unseen)* |
| `proxy_grpo_60steps` | **0.3091** | 0.5218 | 0.2952 | 0.2160 |

### Key Observations

- `proxy_grpo_60steps` improved `seen` (`0.4823 → 0.5218`, `+0.0395`) while keeping `unseen` intact (`0.2120 → 0.2160`, `+0.0040`), raising the proxy objective from `0.3025` to `0.3091` (`+0.0066`) and reducing mean generated tokens (`359.77 → 345.18`).
- `sft_baseline_n8000` trained on all 8 families and cannot be compared fairly as a zero-shot-unseen proxy (and starter-kit benchmarks show full `train.jsonl` SFT regresses on truly unseen families: `0.245 → 0.213`).

## Training Run Provenance

| Run | Base Params | Steps | Train Loss | Train Wall Time | GPU Hours | Adapter SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `sft_baseline_n8000` | `1,720,574,976` | 500 | `0.1396` | 3852 s | 1.070 | `ee87ee565b46206b1f2c9a781a12bdb7d78042d0523ced2ebd4369e29e5a3912` |
| `proxy_grpo_60steps` | `1,720,574,976` | 60 | `0.0308` | 2855 s | 1.586 | `b060ae8c442020deed5319936528c6c2e715485f119b49b3f1e6b3d79dc1a703` |

Base model shard SHA-256 (`Qwen/Qwen3-1.7B`):
- `model-00001-of-00002.safetensors`: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
- `model-00002-of-00002.safetensors`: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`
