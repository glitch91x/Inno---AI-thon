"""Config-driven 4-bit QLoRA SFT training script for Kaggle T4 x2 (FP16).

Saves competition reproducibility artifacts to ``logs/`` (configurable):
    - ``train_config.json``: resolved hyperparameters, base model, datasets, seeds
    - ``metrics.jsonl``: per-log-step loss, learning rate, eval loss, and reward (if RL)
    - ``hardware_info.json``: GPU model, count, VRAM, elapsed time, and GPU hours

Example:
    python -m src.train_sft --config configs/sft_qwen3_1.7b.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.prompting import format_training_example
from src.utils import (
    compute_file_sha256,
    count_parameters,
    get_hardware_summary,
    get_logger,
    load_yaml,
    read_jsonl,
    save_json,
    set_seed,
)

logger = get_logger(__name__)


def _filter_supported_kwargs(cls_or_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs accepted by ``cls_or_fn`` for cross-version compatibility."""
    sig = inspect.signature(cls_or_fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _extract_prompt_and_response(row: dict[str, Any]) -> tuple[str, str]:
    """Extract raw puzzle string and target response from a training JSONL record."""
    if "question" in row:
        puzzle = str(row["question"])
    elif "prompt" in row:
        puzzle = str(row["prompt"])
    elif "input" in row:
        puzzle = str(row["input"])
    else:
        raise KeyError(
            "Training record must contain one of 'question', 'prompt', or 'input'."
        )

    if "solution" in row and row["solution"]:
        response = str(row["solution"])
    elif "completion" in row and row["completion"]:
        response = str(row["completion"])
    elif "response" in row and row["response"]:
        response = str(row["response"])
    elif "answer" in row:
        response = f"ANSWER: {row['answer']}"
    else:
        raise KeyError(
            "Training record must contain one of 'solution', 'completion', 'response', or 'answer'."
        )
    return puzzle, response


def _dataset_manifest(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False}
    return {
        "path": str(p),
        "exists": True,
        "size_bytes": p.stat().st_size,
        "sha256": compute_file_sha256(p),
    }


def _make_metrics_callback(metrics_path: Path, hardware_path: Path, start_time: float):
    """Build a ``TrainerCallback`` logging step metrics and GPU hours."""
    from transformers import TrainerCallback

    class CompetitionLoggingCallback(TrainerCallback):
        def __init__(self) -> None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = metrics_path.open("w", encoding="utf-8")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if getattr(state, "is_world_process_zero", True) is False:
                return

            record: dict[str, Any] = {
                "step": int(state.global_step),
                "epoch": float(state.epoch) if state.epoch is not None else None,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            for key in ("loss", "eval_loss", "learning_rate", "grad_norm", "reward", "rewards/mean"):
                if key in logs:
                    record[key] = float(logs[key]) if isinstance(logs[key], (int, float)) else logs[key]

            self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._handle.flush()

        def on_train_end(self, args, state, control, **kwargs):
            self._handle.close()
            if getattr(state, "is_world_process_zero", True) is False:
                return
            elapsed_seconds = time.time() - start_time
            hw = get_hardware_summary()
            effective_gpu_count = max(1, int(hw.get("gpu_count", 0))) if hw.get("gpu_count", 0) > 0 else 0
            hw.update(
                {
                    "end_time_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": round(elapsed_seconds, 2),
                    "total_gpu_hours": round((elapsed_seconds / 3600.0) * effective_gpu_count, 6),
                    "global_step": int(state.global_step),
                }
            )
            save_json(hw, hardware_path)

    return CompetitionLoggingCallback()


def build_datasets(
    train_file: str,
    eval_file: str | None,
    tokenizer: Any,
    enable_thinking: bool | None = None,
):
    """Load JSONL files and format them as chat-templated text datasets."""
    from datasets import Dataset

    def _to_hf_dataset(file_path: str) -> Dataset:
        rows = read_jsonl(file_path)
        texts = []
        for row in rows:
            puzzle, response = _extract_prompt_and_response(row)
            texts.append(
                format_training_example(
                    puzzle=puzzle,
                    response=response,
                    tokenizer=tokenizer,
                    enable_thinking=enable_thinking,
                )
            )
        return Dataset.from_dict({"text": texts})

    train_ds = _to_hf_dataset(train_file)
    eval_ds = _to_hf_dataset(eval_file) if eval_file else None
    return train_ds, eval_ds


def train(config: dict[str, Any], allow_bf16: bool = False) -> None:
    """Run QLoRA SFT training using the provided configuration dictionary."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    seed = int(config.get("seed", 42))
    set_seed(seed)

    model_name = str(config.get("model_name", "Qwen/Qwen3-1.7B"))
    trust_remote_code = bool(config.get("trust_remote_code", False))
    data_cfg = dict(config.get("data", {}))
    quant_cfg = dict(config.get("quantization", {}))
    lora_cfg = dict(config.get("lora", {}))
    train_cfg = dict(config.get("training", {}))

    if bool(train_cfg.get("bf16", False)) and not allow_bf16:
        raise ValueError(
            "bf16=true is disabled by default for Kaggle T4 compatibility (no native BF16). "
            "Set fp16=true / bf16=false, or pass --allow-bf16 explicitly."
        )

    train_file = data_cfg.get("train_file")
    if not train_file:
        raise ValueError("Config must specify data.train_file.")
    eval_file = data_cfg.get("eval_file")
    max_seq_length = int(data_cfg.get("max_seq_length", 2048))

    output_dir = Path(train_cfg.get("output_dir", "checkpoints/sft_qwen3_1.7b"))
    logs_dir = Path(train_cfg.get("logs_dir", "logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    enable_thinking = train_cfg.get("enable_thinking", None)

    start_time = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    initial_hw = get_hardware_summary()
    initial_hw["start_time_utc"] = start_iso
    save_json(initial_hw, logs_dir / "hardware_info.json")

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype_name = str(quant_cfg.get("bnb_4bit_compute_dtype", "float16")).lower()
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if compute_dtype_name not in dtype_map:
        raise ValueError(f"Unsupported bnb_4bit_compute_dtype: {compute_dtype_name}")
    compute_dtype = dtype_map[compute_dtype_name]
    if compute_dtype == torch.bfloat16 and not allow_bf16:
        raise ValueError(
            "bfloat16 compute dtype is disabled by default for T4 compatibility. "
            "Use float16 or pass --allow-bf16."
        )

    load_in_4bit = bool(quant_cfg.get("load_in_4bit", True))
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": torch.float16 if bool(train_cfg.get("fp16", True)) else torch.float32,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"

    logger.info("Loading base model: %s (4-bit=%s, dtype=%s)", model_name, load_in_4bit, compute_dtype_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.use_cache = False

    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        )
    elif bool(train_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()

    base_params = count_parameters(model, enforce_limit=False)
    logger.info("Loaded model parameter tensor count (unique storage): %s", f"{base_params:,}")

    lora_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info("Loading and templating datasets...")
    train_ds, eval_ds = build_datasets(
        train_file=train_file,
        eval_file=eval_file,
        tokenizer=tokenizer,
        enable_thinking=enable_thinking,
    )
    logger.info("Prepared %d train examples%s", len(train_ds), f" and {len(eval_ds)} eval examples" if eval_ds else "")

    train_config_log = {
        "timestamp_utc": start_iso,
        "base_model": model_name,
        "seed": seed,
        "datasets": {
            "train": _dataset_manifest(train_file),
            "eval": _dataset_manifest(eval_file),
        },
        "quantization": quant_cfg,
        "lora": lora_cfg,
        "training": train_cfg,
        "data": data_cfg,
        "num_train_examples": len(train_ds),
        "num_eval_examples": len(eval_ds) if eval_ds else 0,
    }
    save_json(train_config_log, logs_dir / "train_config.json")

    raw_sft_args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 2)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 2)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "fp16": bool(train_cfg.get("fp16", True)),
        "bf16": bool(train_cfg.get("bf16", False)),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "optim": str(train_cfg.get("optim", "paged_adamw_8bit")),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "save_steps": int(train_cfg.get("save_steps", 100)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 2)),
        "report_to": str(train_cfg.get("report_to", "none")),
        "seed": seed,
        "data_seed": seed,
        "dataset_text_field": "text",
        "packing": bool(train_cfg.get("packing", False)),
        "max_length": max_seq_length,
        "max_seq_length": max_seq_length,
    }

    if eval_ds is not None:
        raw_sft_args["eval_steps"] = int(train_cfg.get("eval_steps", 100))
        raw_sft_args["eval_strategy"] = "steps"
        raw_sft_args["evaluation_strategy"] = "steps"
    else:
        raw_sft_args["eval_strategy"] = "no"
        raw_sft_args["evaluation_strategy"] = "no"

    sft_config = SFTConfig(**_filter_supported_kwargs(SFTConfig, raw_sft_args))

    callback = _make_metrics_callback(
        metrics_path=logs_dir / "metrics.jsonl",
        hardware_path=logs_dir / "hardware_info.json",
        start_time=start_time,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "callbacks": [callback],
        "dataset_text_field": "text",
        "max_seq_length": max_seq_length,
        "packing": bool(train_cfg.get("packing", False)),
    }
    trainer = SFTTrainer(**_filter_supported_kwargs(SFTTrainer, trainer_kwargs))

    logger.info("Starting SFT training...")
    trainer.train()

    logger.info("Saving adapter and tokenizer to %s", output_dir)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Training complete. Logs saved under %s", logs_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QLoRA SFT training (FP16, T4-compatible)."
    )
    parser.add_argument(
        "--config",
        default="configs/sft_qwen3_1.7b.yaml",
        help="Path to YAML training config.",
    )
    parser.add_argument("--train-file", default=None, help="Override data.train_file.")
    parser.add_argument("--eval-file", default=None, help="Override data.eval_file.")
    parser.add_argument("--output-dir", default=None, help="Override training.output_dir.")
    parser.add_argument("--logs-dir", default=None, help="Override training.logs_dir.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps.")
    parser.add_argument(
        "--allow-bf16",
        action="store_true",
        help="Allow BF16 (disabled by default for Kaggle T4 safety).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    if args.train_file is not None:
        config.setdefault("data", {})["train_file"] = args.train_file
    if args.eval_file is not None:
        config.setdefault("data", {})["eval_file"] = args.eval_file
    if args.output_dir is not None:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.logs_dir is not None:
        config.setdefault("training", {})["logs_dir"] = args.logs_dir
    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_steps is not None:
        config.setdefault("training", {})["max_steps"] = args.max_steps

    train(config, allow_bf16=args.allow_bf16)


if __name__ == "__main__":
    main()
