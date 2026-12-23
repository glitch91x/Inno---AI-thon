"""Merge a trained LoRA adapter into the base model and record SHA-256 hashes.

Verifies the competition parameter budget (<= 2.0B parameters, tied embeddings
counted once), writes merged ``.safetensors`` weights to ``--output-dir``, and
records SHA-256 hashes in ``<logs-dir>/weights_sha256.json``.

Example:
    python -m src.merge_weights \
        --base-model Qwen/Qwen3-1.7B \
        --adapter-dir checkpoints/sft_qwen3_1.7b \
        --output-dir weights/ \
        --logs-dir logs/
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from src.utils import (
    MAX_PARAMETERS_LIMIT,
    compute_dir_sha256,
    count_parameters,
    get_logger,
    save_json,
)

logger = get_logger(__name__)


def merge_and_export(
    base_model_name: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    logs_dir: str | Path,
    *,
    dtype_name: str = "float16",
    device_map: str = "cpu",
    trust_remote_code: bool = False,
    max_shard_size: str = "5GB",
) -> dict[str, object]:
    """Merge LoRA adapter weights into ``base_model_name`` and save safetensors."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_name.lower() not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    torch_dtype = dtype_map[dtype_name.lower()]

    adapter_path = Path(adapter_dir)
    out_path = Path(output_dir)
    logs_path = Path(logs_dir)

    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    out_path.mkdir(parents=True, exist_ok=True)
    logs_path.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base model %s (dtype=%s, device_map=%s)", base_model_name, dtype_name, device_map)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )

    logger.info("Loading and merging LoRA adapter from %s", adapter_path)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged_model = peft_model.merge_and_unload()

    total_params = count_parameters(
        merged_model,
        enforce_limit=True,
        max_params=MAX_PARAMETERS_LIMIT,
    )
    logger.info(
        "Merged model verified: %s unique parameters (limit: %s)",
        f"{total_params:,}",
        f"{MAX_PARAMETERS_LIMIT:,}",
    )

    logger.info("Saving merged safetensors to %s", out_path)
    merged_model.save_pretrained(
        out_path,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )

    tokenizer_source = str(adapter_path) if (adapter_path / "tokenizer_config.json").is_file() else base_model_name
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.save_pretrained(out_path)

    hashes = compute_dir_sha256(out_path)
    report: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model_name,
        "adapter_dir": str(adapter_path),
        "output_dir": str(out_path),
        "dtype": dtype_name,
        "total_parameters": total_params,
        "max_parameters_limit": MAX_PARAMETERS_LIMIT,
        "within_limit": total_params <= MAX_PARAMETERS_LIMIT,
        "weights_sha256": hashes,
    }
    sha_file = save_json(report, logs_path / "weights_sha256.json")
    logger.info("Saved weights SHA-256 manifest (%d files) to %s", len(hashes), sha_file)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into a base model and export safetensors."
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3-1.7B",
        help="Base model HuggingFace ID or local path.",
    )
    parser.add_argument(
        "--adapter-dir",
        required=True,
        help="Path to trained LoRA adapter checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="weights/",
        help="Directory to write merged safetensors and tokenizer.",
    )
    parser.add_argument(
        "--logs-dir",
        default="logs/",
        help="Directory to write weights_sha256.json.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        help="Export dtype (default: float16 for T4 compatibility).",
    )
    parser.add_argument(
        "--device-map",
        default="cpu",
        help="Device map used while merging (default: cpu to avoid VRAM OOM).",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Maximum safetensors shard size.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom modeling code if required by the base model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_and_export(
        base_model_name=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        logs_dir=args.logs_dir,
        dtype_name=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        max_shard_size=args.max_shard_size,
    )


if __name__ == "__main__":
    main()
