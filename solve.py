"""Offline inference entry point for Innov-AI-tion: Small Brain, Big Reasoning.

Exact competition command:
    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

Strict compliance guarantees:
    - Enforces completely offline execution (no Hub/network calls).
    - Enforces total parameters <= 2.0B (tied embeddings counted once).
    - Enforces ``max_new_tokens <= 1024`` per generation call.
    - Passes raw puzzle strings directly into the LLM chat prompt with zero
      external solvers, code execution, retrieval, or puzzle-text parsing.
    - Extracts answers strictly after the last ``ANSWER:`` line and optionally
      applies majority voting across ``n_samples`` generations.
    - Writes ``predictions.csv``, ``generations.jsonl``, and ``run_info.json``.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Enforce offline execution before importing HuggingFace / vLLM libraries.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from src.prompting import build_chat_prompt, extract_answer, majority_vote
from src.utils import (
    MAX_PARAMETERS_LIMIT,
    compute_dir_sha256,
    count_parameters,
    count_parameters_from_safetensors,
    get_logger,
    load_yaml,
    read_jsonl,
    save_json,
    set_seed,
    write_jsonl,
)

MAX_NEW_TOKENS_LIMIT = 1024

logger = get_logger(__name__)


def _read_raw_puzzle_fields(row: dict[str, Any], index: int) -> tuple[str, str]:
    """Read (id, raw_puzzle_text) without inspecting or classifying puzzle content."""
    item_id = str(row.get("id", f"{index:05d}"))
    for key in ("question", "prompt", "input", "puzzle"):
        if key in row and row[key] is not None:
            return item_id, str(row[key])
    raise KeyError(
        f"Input record {item_id} missing puzzle text key ('question', 'prompt', 'input', or 'puzzle')."
    )


def _generate_with_vllm(
    prompts: list[str],
    weights_dir: Path,
    *,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    dtype: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    enforce_eager: bool,
) -> tuple[list[list[dict[str, Any]]], int]:
    """Run batched offline generation using vLLM."""
    from vllm import LLM, SamplingParams

    total_params = count_parameters_from_safetensors(
        weights_dir,
        enforce_limit=True,
        max_params=MAX_PARAMETERS_LIMIT,
    )

    logger.info(
        "Initializing vLLM offline from %s (params=%s, dtype=%s)",
        weights_dir,
        f"{total_params:,}",
        dtype,
    )
    llm = LLM(
        model=str(weights_dir),
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
        seed=seed,
        trust_remote_code=False,
    )

    sampling_params = SamplingParams(
        n=n_samples,
        max_tokens=max_new_tokens,
        temperature=temperature if n_samples > 1 or temperature > 0.0 else 0.0,
        top_p=top_p if temperature > 0.0 else 1.0,
        top_k=top_k if temperature > 0.0 else -1,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )

    outputs = llm.generate(prompts, sampling_params)
    all_samples: list[list[dict[str, Any]]] = []
    for request_output in outputs:
        puzzle_samples: list[dict[str, Any]] = []
        for comp in request_output.outputs:
            text = comp.text
            token_count = len(comp.token_ids)
            puzzle_samples.append(
                {
                    "text": text,
                    "num_tokens": int(token_count),
                    "extracted_answer": extract_answer(text),
                }
            )
        all_samples.append(puzzle_samples)

    return all_samples, total_params


def _generate_with_transformers(
    prompts: list[str],
    weights_dir: Path,
    tokenizer: Any,
    *,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    batch_size: int,
    dtype: str,
) -> tuple[list[list[dict[str, Any]]], int]:
    """Run batched offline generation using HuggingFace ``transformers``."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype.lower(), torch.float16)
    if not torch.cuda.is_available() and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    logger.info("Loading model offline with transformers from %s", weights_dir)
    model = AutoModelForCausalLM.from_pretrained(
        str(weights_dir),
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()

    total_params = count_parameters(
        model,
        enforce_limit=True,
        max_params=MAX_PARAMETERS_LIMIT,
    )
    logger.info("Verified model parameters: %s (limit: %s)", f"{total_params:,}", f"{MAX_PARAMETERS_LIMIT:,}")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "num_return_sequences": n_samples,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        if top_k > 0:
            gen_kwargs["top_k"] = top_k

    all_samples: list[list[dict[str, Any]]] = []
    target_device = next(model.parameters()).device

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
            ).to(target_device)
            input_width = encoded["input_ids"].shape[1]

            generated = model.generate(**encoded, **gen_kwargs)
            new_tokens = generated[:, input_width:]

            for i in range(len(batch_prompts)):
                puzzle_samples: list[dict[str, Any]] = []
                for s in range(n_samples):
                    seq = new_tokens[i * n_samples + s]
                    # Count generated tokens up to (and including) the first EOS if present.
                    eos_id = tokenizer.eos_token_id
                    if eos_id is not None:
                        eos_positions = (seq == eos_id).nonzero(as_tuple=False)
                        if eos_positions.numel() > 0:
                            seq = seq[: int(eos_positions[0].item()) + 1]
                    text = tokenizer.decode(seq, skip_special_tokens=True)
                    puzzle_samples.append(
                        {
                            "text": text,
                            "num_tokens": int(seq.numel()),
                            "extracted_answer": extract_answer(text),
                        }
                    )
                all_samples.append(puzzle_samples)

    return all_samples, total_params


def write_predictions_csv(rows: list[dict[str, str]], path: Path) -> None:
    """Write ``predictions.csv`` with ``id,prediction`` columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "prediction"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline LLM solver for Innov-AI-tion: Small Brain, Big Reasoning."
    )
    parser.add_argument("--input", required=True, help="Path to input JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Directory for output files.")
    parser.add_argument("--weights-dir", required=True, help="Path to local merged weights.")
    parser.add_argument(
        "--config",
        default="configs/inference.yaml",
        help="Optional YAML config with default inference parameters.",
    )
    parser.add_argument(
        "--backend",
        choices=("vllm", "transformers"),
        default=None,
        help="Generation backend (default: from config or vllm).",
    )
    parser.add_argument("--n-samples", type=int, default=None, help="Samples per puzzle for voting.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per call (strictly <= 1024).",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling top_p.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling parameter.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for transformers backend.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=None,
        help="Pass enable_thinking=True to chat template if supported.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()

    cfg: dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        cfg = load_yaml(cfg_path)

    backend = args.backend or str(cfg.get("backend", "vllm"))
    n_samples = int(args.n_samples if args.n_samples is not None else cfg.get("n_samples", 1))
    max_new_tokens = int(
        args.max_new_tokens if args.max_new_tokens is not None else cfg.get("max_new_tokens", 1024)
    )
    temperature = float(
        args.temperature if args.temperature is not None else cfg.get("temperature", 0.6)
    )
    top_p = float(args.top_p if args.top_p is not None else cfg.get("top_p", 0.95))
    top_k = int(args.top_k if args.top_k is not None else cfg.get("top_k", 20))
    repetition_penalty = float(cfg.get("repetition_penalty", 1.0))
    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 16))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    dtype = str(cfg.get("dtype", "float16"))
    enable_thinking = (
        args.enable_thinking
        if args.enable_thinking is not None
        else cfg.get("enable_thinking", False)
    )

    if not (1 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT):
        raise ValueError(
            f"max_new_tokens={max_new_tokens} violates competition limit (1..{MAX_NEW_TOKENS_LIMIT})."
        )
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    set_seed(seed)

    weights_dir = Path(args.weights_dir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"Weights directory not found: {weights_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Computing SHA-256 hashes of weight files in %s", weights_dir)
    weights_sha256 = compute_dir_sha256(weights_dir)

    raw_rows = read_jsonl(args.input)
    ids: list[str] = []
    raw_puzzles: list[str] = []
    for idx, row in enumerate(raw_rows):
        item_id, raw_puzzle = _read_raw_puzzle_fields(row, idx)
        ids.append(item_id)
        raw_puzzles.append(raw_puzzle)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(weights_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    # Pass ONLY the raw puzzle string into the LLM prompt template.
    prompts = [
        build_chat_prompt(puzzle, tokenizer, enable_thinking=enable_thinking)
        for puzzle in raw_puzzles
    ]

    logger.info(
        "Running %d puzzles | backend=%s | n_samples=%d | max_new_tokens=%d",
        len(prompts),
        backend,
        n_samples,
        max_new_tokens,
    )

    if backend == "vllm":
        all_samples, total_params = _generate_with_vllm(
            prompts=prompts,
            weights_dir=weights_dir,
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seed=seed,
            dtype=dtype,
            tensor_parallel_size=int(cfg.get("tensor_parallel_size", 1)),
            gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.90)),
            max_model_len=int(cfg.get("max_model_len", 4096)),
            enforce_eager=bool(cfg.get("enforce_eager", False)),
        )
    else:
        all_samples, total_params = _generate_with_transformers(
            prompts=prompts,
            weights_dir=weights_dir,
            tokenizer=tokenizer,
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            batch_size=batch_size,
            dtype=dtype,
        )

    prediction_rows: list[dict[str, str]] = []
    generation_rows: list[dict[str, Any]] = []
    total_generated_tokens_all = 0

    for item_id, samples in zip(ids, all_samples):
        extracted_candidates = [s["extracted_answer"] for s in samples]
        voted = majority_vote(extracted_candidates)
        prediction = voted if voted is not None else ""
        puzzle_tokens = sum(int(s["num_tokens"]) for s in samples)
        total_generated_tokens_all += puzzle_tokens

        prediction_rows.append({"id": item_id, "prediction": prediction})
        generation_rows.append(
            {
                "id": item_id,
                "prediction": prediction,
                "num_samples": len(samples),
                "total_generated_tokens": puzzle_tokens,
                "samples": samples,
            }
        )

    elapsed_seconds = time.time() - start_time

    write_predictions_csv(prediction_rows, output_dir / "predictions.csv")
    write_jsonl(generation_rows, output_dir / "generations.jsonl")
    run_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_parameters": total_params,
        "max_parameters_limit": MAX_PARAMETERS_LIMIT,
        "within_parameter_limit": total_params <= MAX_PARAMETERS_LIMIT,
        "weights_dir": str(weights_dir),
        "weights_sha256": weights_sha256,
        "backend": backend,
        "offline_enforced": True,
        "n_samples": n_samples,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "num_puzzles": len(ids),
        "total_generated_tokens": total_generated_tokens_all,
        "elapsed_seconds": round(elapsed_seconds, 2),
    }
    save_json(run_info, output_dir / "run_info.json")
    logger.info(
        "Done in %.2fs. Wrote predictions.csv, generations.jsonl, and run_info.json to %s",
        elapsed_seconds,
        output_dir,
    )


if __name__ == "__main__":
    main()
