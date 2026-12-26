# Experiment Scoreboard

All scores below were verified locally by running `kit/evaluate.py` on the saved `predictions.csv` outputs from our Kaggle bundles against the starter-kit `data/dev.jsonl` (1,000 labelled puzzles: 8 families × 125 each).

## Local 3-Split Proxy Scoreboard (Primary Selection Metric)

Weighted geometric mean via `kit/evaluate.py`:

$$\text{OBJECTIVE} = \text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$$

- **`seen`:** `arith`, `blood`, `calendar`, `coding`, `direction`, `scheduling` (difficulty 1–2)
- **`harder`:** `arith`, `blood`, `calendar`, `coding`, `direction`, `scheduling` (difficulty 3)
- **`unseen`:** `seating`, `series` (all difficulties 1–3, n = 125 each)
- **Empty (`unseen / total`):** puzzles with an empty extracted answer in `predictions.csv`.

| Run | OBJECTIVE | `seen` | `harder` | `unseen` (`seating`/`series`) | Empty (`unseen / total`) | MeanTok |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (`Qwen/Qwen3-1.7B`) | `0.3573` | `0.3831` | `0.2436` | `0.4520 (0.432/0.472)` | `18 / 119` | `359.8` |
| LoRA SFT Baseline (`sft_baseline_n8000`) *(saw all 8 fams)* | `0.5459` | `0.6349` | `0.4538` | `0.5600 (0.408/0.712)` | `1 / 6` | `169.6` |
| Proxy SFT `bd`-only (`proxy_bd_sft_n1200`) *(saw `blood`,`direction` d1–2 only)* | `0.2673` | `0.3880` | `0.2386` | `0.2200 (0.136/0.304)` | `56 / 141` | `173.3` |
| Proxy GRPO 60-step (`proxy_grpo_60steps`) | `0.3704` | `0.4032` | `0.2550` | `0.4600 (0.392/0.528)` | `21 / 101` | `345.2` |
| Proxy GRPO 80-step+ (`2e-5`, `len640`) (`proxy_grpo_80s_len640_lr2e5`) | `0.3837` | `0.4191` | `0.2696` | `0.4680 (0.424/0.512)` | `25 / 105` | `387.8` |
| Proxy GRPO Stage 2 60-step (`proxy_grpo_stage2_60s`) *(resumed, `beta=0.02`, `len_bonus=0.15`)* | `0.3809` | `0.4225` | `0.2734` | `0.4520 (0.352/0.552)` | `13 / 50` | `323.7` |
| **Proxy GRPO Soup 50/50 (`proxy_grpo_soup50`)** *(r=32, α=32 concat of 80s + Stage 2)* | **`0.4015`** | **`0.4226`** | **`0.3041`** | **`0.4760 (0.448/0.504)`** | **`12 / 63`** | **`359.2`** |

> **Note:** `sft_baseline_n8000` was trained on all 8 families in `train.jsonl`, so its `unseen` score is in-distribution (not comparable to zero-shot/GRPO proxy runs as a generalization check). Starter-kit benchmarks confirm full-data SFT hurts truly unseen families (`0.245 → 0.213`).
>
> **Soup 50/50:** `proxy_grpo_soup50` is an exact 50/50 rank-concatenated LoRA soup (`r=32`, `lora_alpha=32`) combining `proxy_grpo_80s_len640_lr2e5` and `proxy_grpo_stage2_60s` (no separate training log). Its 3-split proxy scores above were computed directly from `out_proxy_grpo_soup50_dev/predictions.csv` using `kit/evaluate.py`.

## Official Starter-Kit Reference (Hidden-Test-Like Split)

Reported in the starter kit `README.md` for `Qwen/Qwen3-1.7B`:

| Run | Official Objective | Note |
|---|---:|---|
| Starter-kit Zero-shot | `0.245` | Provided reference |
| Starter-kit LoRA SFT | `0.213` | Fine-tuning on `train.jsonl` alone hurts unseen puzzle types |

## Full `dev.jsonl` Scoreboard (1,000 Puzzles, Single Split)

| Run | Dev Acc / Obj | Mean Gen Tokens | Max-Tok (1024) Hits | Answered | Inference Wall Time | GPUs | Training Logs |
|---|---:|---:|---:|---:|---:|---|---|
| `zeroshot` (`Qwen/Qwen3-1.7B`) | **0.3630** | 359.77 | 72 | 1000/1000 | 2081.4 s | 2× Tesla T4 | — |
| `sft_baseline_n8000` (LoRA r=16, n=8000) | **0.5690** | 169.59 | 3 | 1000/1000 | 810.7 s | 2× Tesla T4 | `logs/sft_baseline_n8000/` |
| `proxy_bd_sft_n1200` (LoRA r=16, bd d1–2, n=1200) | **0.3010** | 173.33 | 21 | 1000/1000 | 1574.5 s | 2× Tesla T4 | `logs/proxy_bd_sft_n1200/` |
| `proxy_grpo_60steps` (LoRA r=16, 60 steps) | **0.3780** | 345.18 | 66 | 1000/1000 | 1764.8 s | 2× Tesla T4 | `logs/proxy_grpo_60steps/` |
| `proxy_grpo_80s_len640_lr2e5` (LoRA r=16, 80 steps, len640) | **0.3910** | 387.82 | 63 | 1000/1000 | 1876.2 s | 2× Tesla T4 | `logs/proxy_grpo_80s_len640_lr2e5/` |
| `proxy_grpo_stage2_60s` (LoRA r=16, 60 steps, resumed) | **0.3910** | 323.67 | 28 | 1000/1000 | 1675.5 s | 2× Tesla T4 | `logs/proxy_grpo_stage2_60s/` |
| **`proxy_grpo_soup50`** (LoRA r=32, α=32, 50/50 soup) | **0.4050** | 359.21 | 37 | 1000/1000 | 1648.2 s | 2× Tesla T4 | — *(soup of 80s + Stage 2)* |

### Per-Family Accuracy on Full `dev.jsonl` (n = 125 per family)

| Family | `zeroshot` | `sft_baseline_n8000` | `proxy_bd_sft_n1200` | `proxy_grpo_60steps` | `proxy_grpo_80s_len640_lr2e5` | `proxy_grpo_stage2_60s` | `proxy_grpo_soup50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arith` | 89/125 (`0.712`) | 103/125 (`0.824`) | 73/125 (`0.584`) | 87/125 (`0.696`) | 82/125 (`0.656`) | 82/125 (`0.656`) | 82/125 (`0.656`) |
| `blood` | 28/125 (`0.224`) | 90/125 (`0.720`) | 53/125 (`0.424`) | 30/125 (`0.240`) | 33/125 (`0.264`) | 34/125 (`0.272`) | 35/125 (`0.280`) |
| `calendar` | 49/125 (`0.392`) | 54/125 (`0.432`) | 29/125 (`0.232`) | 54/125 (`0.432`) | 53/125 (`0.424`) | 54/125 (`0.432`) | 55/125 (`0.440`) |
| `coding` | 27/125 (`0.216`) | 45/125 (`0.360`) | 9/125 (`0.072`) | 26/125 (`0.208`) | 39/125 (`0.312`) | 32/125 (`0.256`) | 37/125 (`0.296`) |
| `direction` | 25/125 (`0.200`) | 88/125 (`0.704`) | 57/125 (`0.456`) | 24/125 (`0.192`) | 29/125 (`0.232`) | 31/125 (`0.248`) | 32/125 (`0.256`) |
| `scheduling` | 32/125 (`0.256`) | 49/125 (`0.392`) | 25/125 (`0.200`) | 42/125 (`0.336`) | 38/125 (`0.304`) | 45/125 (`0.360`) | 45/125 (`0.360`) |
| `seating` | 54/125 (`0.432`) | 51/125 (`0.408`) | 17/125 (`0.136`) | 49/125 (`0.392`) | 53/125 (`0.424`) | 44/125 (`0.352`) | 56/125 (`0.448`) |
| `series` | 59/125 (`0.472`) | 89/125 (`0.712`) | 38/125 (`0.304`) | 66/125 (`0.528`) | 64/125 (`0.512`) | 69/125 (`0.552`) | 63/125 (`0.504`) |
| **Macro Avg** | **0.3630** | **0.5690** | **0.3010** | **0.3780** | **0.3910** | **0.3910** | **0.4050** |

## Key Findings

- **`proxy_grpo_soup50` is the best proxy model**, breaking `0.40` on **both** metrics:
  - Proxy Objective: `0.3573 → 0.4015` (**`+0.0442`** vs zero-shot, **`+0.0178`** vs best single GRPO checkpoint).
  - Full `dev.jsonl`: `0.3630 → 0.4050` (**`+0.0420`** vs zero-shot).
  - All 3 splits improved sharply: `seen` `0.3831 → 0.4226` (`+0.0395`), `harder` `0.2436 → 0.3041` (`+0.0605`), `unseen` `0.4520 → 0.4760` (`+0.0240`).
  - Nearly halved empty answers (`119 → 63` total, `18 → 12` unseen) and max-token truncations (`72 → 37`) while keeping `MeanTok` flat (`359.8 → 359.2`).
- **`proxy_grpo_stage2_60s`** traded `seating` (`0.424 → 0.352`) for `series` (`0.512 → 0.552`), `scheduling` (`0.304 → 0.360`), `blood`, `direction`, and `calendar`, while cutting total empty answers from `105 → 50` (`unseen` `25 → 13`) and mean tokens from `387.8 → 323.7`. Its complementary errors with `proxy_grpo_80s_len640_lr2e5` made the 50/50 rank-concatenated soup jump strongly.
- **`proxy_grpo_80s_len640_lr2e5`** improved all three splits over zero-shot (`0.3573 → 0.3837`), while **`proxy_grpo_60steps`** reached `0.3704` (`+0.0131`).
- **`proxy_bd_sft_n1200`** (LoRA SFT on `blood`/`direction` d1–2 only) collapsed on unseen families (`0.4520 → 0.2200`, Full `dev.jsonl` `0.3010`), confirming narrow SFT causes severe catastrophic forgetting.

## Training Run Provenance

| Run | Base Params | Steps | Train Loss | Train Wall Time | GPU Hours | Peak VRAM | Adapter SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| `sft_baseline_n8000` | `1,720,574,976` | 500 | `0.1396` | 3852 s | 1.070 | — | `ee87ee565b46206b1f2c9a781a12bdb7d78042d0523ced2ebd4369e29e5a3912` |
| `proxy_bd_sft_n1200` | `1,720,574,976` | 75 | `0.3540` | 336 s | 0.093 | — | `897a3dda48e02f943677a2872272ef9f89e26736a8573670f55950636199f77f` |
| `proxy_grpo_60steps` | `1,720,574,976` | 60 | `0.0308` | 2855 s | 1.586 | 5.411 GB | `b060ae8c442020deed5319936528c6c2e715485f119b49b3f1e6b3d79dc1a703` |
| `proxy_grpo_80s_len640_lr2e5` | `1,720,574,976` | 80 | `0.0445` | 4793 s | 2.663 | 5.635 GB | `461fdc3590ce3c1097df1c7e0be6124e12e7b9953ed821010f96032816b7cf80` |
| `proxy_grpo_stage2_60s` | `1,720,574,976` | 60 | `0.0353` | 3838 s | 2.132 | 5.718 GB | `b369fe63703dfcbe36c8ced5c8f2a2569f7df34b72c3f4b01a2f1e14e3745856` |
| `proxy_grpo_soup50` | `1,720,574,976` | — | — | — | — | — | `1e2ce6c0985cbdde4e0600c0c46e54a769cef37c7df3296c6f863b60b77fdc95` |

Base model shard SHA-256 (`Qwen/Qwen3-1.7B`):
- `model-00001-of-00002.safetensors`: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
- `model-00002-of-00002.safetensors`: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`
