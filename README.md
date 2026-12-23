# Innov-AI-tion: Small Brain, Big Reasoning

Repository for the **Innov-AI-tion: Small Brain, Big Reasoning** (Elan & nVision 2027, IIT Hyderabad) ML competition.

## Overview

Train and evaluate a compact reasoning language model (at most **2.0B** total parameters at inference, tied embeddings counted once) that solves logic and reasoning puzzles purely through autoregressive chain-of-thought generation ending with an `ANSWER: <answer>` line.

### Competition Constraints

- **Parameter Limit:** Total parameters at inference `<= 2.0B` (tied embeddings counted once). Default base model: `Qwen/Qwen3-1.7B`.
- **Offline Inference (`solve.py`):**
  - Runs completely offline via:
    ```bash
    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
    ```
  - Outputs `predictions.csv`, `generations.jsonl`, and `run_info.json` to `--output-dir`.
  - **No** external solvers, **no** code execution, **no** retrieval/lookup tables, and **no** puzzle-text parsing/classification outside passing the raw puzzle string into the LLM prompt and extracting the text after the last `ANSWER:` line.
  - `max_new_tokens <= 1024` per generation call. Multiple samples (`n_samples`) with majority voting on the extracted `ANSWER:` line are supported.
  - Designed for batched `vLLM` inference (< 120 minutes for ~2,000 puzzles on 1x RTX 4000 Ada 20 GB or 1x Kaggle T4 16 GB), with a `--backend transformers` fallback for local debugging.
- **Reproducibility:**
  - Training targets free Kaggle GPUs (**2x NVIDIA T4, 16 GB VRAM each**) using **FP16** and **4-bit QLoRA** (no BF16 hardware assumption).
  - Automatic logging to `logs/`: `train_config.json`, `metrics.jsonl`, `hardware_info.json`, and `weights_sha256.json`.
- **Objective Metric:**
  - Weighted geometric mean: `seen^0.3 * harder^0.3 * unseen^0.4` using Appendix A answer normalization.

## Approach

- **Base Model:** `Qwen/Qwen3-1.7B`
- **Fine-Tuning Strategy:** 4-bit QLoRA (`nf4`, double quantization, FP16 compute) SFT with step-by-step reasoning traces ending in `ANSWER: <answer>`.
- **Data Strategy:** Combination of practice/official puzzle families, harder compositional variants, and synthetic reasoning traces with verified final answers.
- **Inference Strategy:** Offline batched `vLLM` generation with configurable majority voting (`n_samples`).

> TODO: Document final architecture, curriculum, and ablation findings here.

## Environment Setup

Target runtime stack: Python 3.14, PyTorch 2.13, `transformers` 5.19, `peft` 0.22, `vLLM` 0.32.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Repository Layout

```text
.
├── configs/
│   ├── sft_qwen3_1.7b.yaml
│   └── inference.yaml
├── data/
│   ├── generators/
│   │   ├── practice_gym.py
│   │   └── harder_families.py
│   └── raw/
├── eval/
│   ├── score.py
│   └── error_analysis.py
├── logs/
├── src/
│   ├── prompting.py
│   ├── utils.py
│   ├── train_sft.py
│   └── merge_weights.py
├── solve.py
├── requirements.txt
└── README.md
```

## Data Generation

Generate a local practice dataset with `reasoning-gym`:

```bash
python -m data.generators.practice_gym \
  --output data/synthetic/practice_dev.jsonl \
  --size-per-family 50 \
  --seed 42
```

Generate verified harder linear seating puzzles:

```bash
python -m data.generators.harder_families \
  --output data/synthetic/harder_dev.jsonl \
  --count 50 \
  --seed 42
```

## Training & Reproduction Steps

1. **Train QLoRA SFT adapter (FP16, 4-bit QLoRA, Kaggle T4 x2 compatible):**
   ```bash
   python -m src.train_sft --config configs/sft_qwen3_1.7b.yaml
   ```
   Writes `logs/train_config.json`, `logs/metrics.jsonl`, and `logs/hardware_info.json`.

2. **Merge adapter into standalone safetensors and verify parameter count & SHA-256:**
   ```bash
   python -m src.merge_weights \
     --base-model Qwen/Qwen3-1.7B \
     --adapter-dir checkpoints/sft_qwen3_1.7b \
     --output-dir weights/ \
     --logs-dir logs/
   ```
   Verifies `total_parameters <= 2,000,000,000` (tied embeddings counted once) and writes `logs/weights_sha256.json`.

## Inference & Validation

1. **Run offline inference:**
   ```bash
   python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
   ```
   For local debugging without `vLLM`:
   ```bash
   python solve.py \
     --input data/synthetic/practice_dev.jsonl \
     --output-dir out/ \
     --weights-dir weights/ \
     --backend transformers
   ```

2. **Score predictions (Appendix A normalization + weighted geometric mean):**
   ```bash
   python eval/score.py \
     --gold data/synthetic/practice_dev.jsonl \
     --predictions out/predictions.csv \
     --output out/scores.json
   ```

3. **Run per-family error and format-failure analysis:**
   ```bash
   python eval/error_analysis.py \
     --gold data/synthetic/practice_dev.jsonl \
     --generations out/generations.jsonl \
     --output out/error_analysis.json
   ```

## Dataset, Model, and Tool Disclosures

- **Base Model:** `Qwen/Qwen3-1.7B` (Apache-2.0; verify exact license/revision used for final submission).
- **Datasets:**
  - `reasoning-gym` synthetic practice tasks (local pipeline testing).
  - Custom verified procedural generators under `data/generators/`.
  - TODO: Add official starter kit and any external datasets with licenses/versions.
- **Libraries & Tools:** PyTorch, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `vLLM`, `safetensors`, `PyYAML`, `reasoning-gym`.
- **Compute:** Free Kaggle GPUs (2x NVIDIA T4, 16 GB VRAM each). TODO: Record final total GPU hours from `logs/hardware_info.json`.
