# Experiment Scoreboard

All evaluations below were computed on the starter-kit `dev.jsonl` (1,000 labelled puzzles: 8 families × 125 each) using `kit/evaluate.py` and verified with `kit/validate.py` where applicable.

## Leak-Free 3-Split Proxy Metric

Primary model-selection objective (weighted geometric mean with `0.01` floor per split):

$$\text{ProxyOBJ} = \text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$$

- **`seen`:** `arith`, `blood`, `calendar`, `coding`, `direction`, `scheduling` (difficulty 1–2)
- **`harder`:** `arith`, `blood`, `calendar`, `coding`, `direction`, `scheduling` (difficulty 3)
- **`unseen`:** `seating`, `series` (all difficulties 1–3, n = 125 each — completely held out from proxy RL training)

## Verified Final Comparison Table

| Experiment | ProxyOBJ | Seen | Harder | Unseen | FullDev | Empty | Wall Time | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-Shot (greedy) | `0.3573` | `0.3831` | `0.2436` | `0.4520` | `0.3630` | `119` | — | `Qwen/Qwen3-1.7B` baseline |
| Prod Learnable 8-Fam 80s (greedy, 2:4:1) | — | — | — | — | `0.3720` | `92` | — | Clipped `seating` negative transfer |
| Prod Deep 100s (greedy, heavy d3) | — | — | — | — | `0.3790` | `101` | — | d3 640-tok clipping & scheduling loops |
| GRPO Deep 80s (6-fam d1–d2, `beta=0.02`, `len-bonus=0.0`, greedy) | — | — | — | — | `0.4010` | `85` | — | Clean d1–d2 RL without over-compression |
| Soup 50/50 (`r=32`, greedy) | `0.4015` | `0.4226` | `0.3041` | `0.4760` | `0.4050` | `63` | — | Exact rank-concat of 80s + Stage 2 |
| Cross-Soup 65/35 (`r=32`, greedy) | `0.3996` | `0.4441` | `0.2785` | `0.4840` | `0.4100` | `86` | — | Greedy cross-family soup |
| Grand Soup 50/50 (`r=64`, vLLM `2→3`) | `0.4131` | `0.4383` | `0.2807` | `0.5280` | `0.4180` | `7` | `28.0 min` | Higher unseen, weaker harder |
| Cross-Soup 65/35 (`r=32`, vLLM `2→3`) | `0.4139` | `0.4537` | `0.2874` | `0.5080` | `0.4230` | `14` | `27.6 min` | Strong overall, higher empties |
| **Soup 50/50 (`r=32`, vLLM `2→3`) [FINAL SUBMISSION]** | **`0.4318`** | **`0.4728`** | **`0.3272`** | **`0.4960`** | — | **`6`** | **`27.5 min`** | **VALID; selected winner** |

## 4 Key Technical Findings

1. **Leak-free 3-split proxy exposed SFT catastrophic forgetting on unseen families.** Narrow SFT (`proxy_bd_sft_n1200`) and full-data SFT improve in-distribution families while degrading genuinely unseen puzzle types (starter-kit reference: `0.245 → 0.213`; our `bd`-only proxy SFT dropped `unseen` from `0.4520 → 0.2200`). Holding out `seating` and `series` and optimizing `seen^0.3 * harder^0.3 * unseen^0.4` prevented selecting overfitted checkpoints.
2. **On-policy GRPO with KL anchor (`beta=0.02`) + removing length-bonus over-compression (`len-bonus=0.0`).** Anchoring policy updates to the base reference prevented entropy collapse and formatting drift, while disabling excessive length-bonus incentives stopped premature reasoning truncation and lifted greedy `FullDev` to `0.4010`.
3. **Rollout-cap negative transfer.** Forcing `d3` puzzles and long-horizon `seating` problems into a 640-token RL rollout loop triggered clipping and scheduling loops (e.g., `Prod Deep 100s`: `0.3790`, `101` empties; `Prod Learnable 8-Fam 80s`: `0.3720`, `92` empties). Training clean `d1–d2` 6-family GRPO generalized zero-shot to both `d3` (`harder`) and held-out `unseen` families.
4. **Exact rank-concatenated LoRA Souping (`r=32`) + Offline vLLM Adaptive `2→3` voting.** Merging complementary GRPO adapters via exact rank concatenation (`r=32, alpha=32`) in `float32` on CPU and applying adaptive `2→3` self-consistency voting delivered **`+0.0303` ProxyOBJ** over greedy Soup 50/50 (`0.4015 → 0.4318`) and reduced empty answers from **`63 → 6`** in just `27.5 min` on a single Tesla T4.

## Historical Greedy Proxy Runs & Per-Family Breakdown

| Run | ProxyOBJ | `seen` | `harder` | `unseen` (`seating`/`series`) | Empty (`unseen / total`) | MeanTok |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (`Qwen/Qwen3-1.7B`) | `0.3573` | `0.3831` | `0.2436` | `0.4520 (0.432/0.472)` | `18 / 119` | `359.8` |
| LoRA SFT Baseline (`sft_baseline_n8000`) *(in-dist all 8 fams)* | `0.5459` | `0.6349` | `0.4538` | `0.5600 (0.408/0.712)` | `1 / 6` | `169.6` |
| Proxy SFT `bd`-only (`proxy_bd_sft_n1200`) | `0.2673` | `0.3880` | `0.2386` | `0.2200 (0.136/0.304)` | `56 / 141` | `173.3` |
| Proxy GRPO 60-step (`proxy_grpo_60steps`) | `0.3704` | `0.4032` | `0.2550` | `0.4600 (0.392/0.528)` | `21 / 101` | `345.2` |
| Proxy GRPO 80-step+ (`2e-5`, `len640`) (`proxy_grpo_80s_len640_lr2e5`) | `0.3837` | `0.4191` | `0.2696` | `0.4680 (0.424/0.512)` | `25 / 105` | `387.8` |
| Proxy GRPO Stage 2 60-step (`proxy_grpo_stage2_60s`) | `0.3809` | `0.4225` | `0.2734` | `0.4520 (0.352/0.552)` | `13 / 50` | `323.7` |
| **Proxy GRPO Soup 50/50 (`proxy_grpo_soup50`, greedy)** | **`0.4015`** | **`0.4226`** | **`0.3041`** | **`0.4760 (0.448/0.504)`** | **`12 / 63`** | **`359.2`** |

> **Note:** `sft_baseline_n8000` saw all 8 families in `train.jsonl`, so its `unseen` score is in-distribution and not comparable to zero-shot/GRPO proxy runs. Starter-kit reference on a hidden-test-like split: Zero-shot `0.245` vs. LoRA SFT `0.213`.

### Per-Family Accuracy on Full `dev.jsonl` (Greedy, n = 125 per family)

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

## Training Run Provenance

| Run | Base Params | Steps | Train Loss | Train Wall Time | GPU Hours | Peak VRAM | Adapter SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| `sft_baseline_n8000` | `1,720,574,976` | 500 | `0.1396` | 3852 s | 1.070 | — | `ee87ee565b46206b1f2c9a781a12bdb7d78042d0523ced2ebd4369e29e5a3912` |
| `proxy_bd_sft_n1200` | `1,720,574,976` | 75 | `0.3540` | 336 s | 0.093 | — | `897a3dda48e02f943677a2872272ef9f89e26736a8573670f55950636199f77f` |
| `proxy_grpo_60steps` | `1,720,574,976` | 60 | `0.0308` | 2855 s | 1.586 | 5.411 GB | `b060ae8c442020deed5319936528c6c2e715485f119b49b3f1e6b3d79dc1a703` |
| `proxy_grpo_80s_len640_lr2e5` | `1,720,574,976` | 80 | `0.0445` | 4793 s | 2.663 | 5.635 GB | `461fdc3590ce3c1097df1c7e0be6124e12e7b9953ed821010f96032816b7cf80` |
| `proxy_grpo_stage2_60s` | `1,720,574,976` | 60 | `0.0353` | 3838 s | 2.132 | 5.718 GB | `b369fe63703dfcbe36c8ced5c8f2a2569f7df34b72c3f4b01a2f1e14e3745856` |
| **`proxy_grpo_soup50` [FINAL]** | `1,720,574,976` | — | — | — | — | — | `1e2ce6c0985cbdde4e0600c0c46e54a769cef37c7df3296c6f863b60b77fdc95` |

Base model shard SHA-256 (`Qwen/Qwen3-1.7B`):
- `model-00001-of-00002.safetensors`: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
- `model-00002-of-00002.safetensors`: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`
