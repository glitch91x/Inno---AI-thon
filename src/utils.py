"""Shared utilities for parameter counting, hashing, seeding, I/O, and logging."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

MAX_PARAMETERS_LIMIT = 2_000_000_000
WEIGHT_FILE_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth")


def get_logger(name: str = "inno_aithon", level: int = logging.INFO) -> logging.Logger:
    """Return a configured, idempotent console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch when available."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def count_parameters(
    model: Any,
    *,
    enforce_limit: bool = True,
    max_params: int = MAX_PARAMETERS_LIMIT,
) -> int:
    """Count total unique model parameters, counting tied embeddings only once.

    Parameters sharing underlying storage (for example, tied ``embed_tokens`` and
    ``lm_head`` weights) are deduplicated by ``(storage_ptr, storage_offset, numel)``.
    If ``enforce_limit`` is True, raises ``ValueError`` when the total exceeds
    ``max_params`` (default: 2.0B).
    """
    seen_tensors: set[tuple[int, int, int]] = set()
    total = 0

    for param in model.parameters():
        numel = param.numel()
        if numel == 0:
            continue
        try:
            storage_ptr = param.untyped_storage().data_ptr()
            offset = int(param.storage_offset())
        except Exception:
            try:
                storage_ptr = param.data_ptr()
                offset = 0
            except Exception:
                storage_ptr = 0
                offset = 0

        if storage_ptr == 0:
            # Meta/unallocated tensor fallback: deduplicate by Python object id.
            key = (id(param), -1, numel)
        else:
            key = (storage_ptr, offset, numel)

        if key in seen_tensors:
            continue
        seen_tensors.add(key)
        total += numel

    if enforce_limit and total > max_params:
        raise ValueError(
            f"Model parameter count {total:,} exceeds competition limit of {max_params:,}."
        )
    return total


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a ``.safetensors`` file without loading tensors."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Invalid safetensors file (incomplete metadata): {path}")
    return json.loads(header_bytes.decode("utf-8"))


def count_parameters_from_safetensors(
    weights_dir: str | Path,
    *,
    enforce_limit: bool = True,
    max_params: int = MAX_PARAMETERS_LIMIT,
) -> int:
    """Count unique parameters directly from ``.safetensors`` headers in ``weights_dir``.

    Respects ``tie_word_embeddings`` in ``config.json`` so tied
    ``embed_tokens.weight`` / ``lm_head.weight`` pairs are counted only once.
    Useful when running under ``vLLM`` without double-loading the model.
    """
    directory = Path(weights_dir)
    safetensor_files = sorted(directory.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(
            f"No .safetensors files found in {directory} for header parameter counting."
        )

    tie_word_embeddings = False
    config_path = directory / "config.json"
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    tensor_numels: dict[str, int] = {}
    for sf_path in safetensor_files:
        header = _read_safetensors_header(sf_path)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            shape = meta.get("shape", [])
            numel = 1
            for dim in shape:
                numel *= int(dim)
            tensor_numels[name] = numel

    if tie_word_embeddings and "lm_head.weight" in tensor_numels:
        embed_keys = [
            k
            for k in tensor_numels
            if k.endswith("embed_tokens.weight") or k.endswith("wte.weight")
        ]
        if any(tensor_numels[k] == tensor_numels["lm_head.weight"] for k in embed_keys):
            tensor_numels.pop("lm_head.weight")

    total = sum(tensor_numels.values())
    if enforce_limit and total > max_params:
        raise ValueError(
            f"Model parameter count {total:,} exceeds competition limit of {max_params:,}."
        )
    return total


def compute_file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a single file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dir_sha256(
    weights_dir: str | Path,
    extensions: tuple[str, ...] | None = WEIGHT_FILE_EXTENSIONS,
) -> dict[str, str]:
    """Compute SHA-256 hashes for all weight files in ``weights_dir``.

    Args:
        weights_dir: Directory containing exported model weights.
        extensions: File suffixes to include. Pass ``None`` to hash every file.

    Returns:
        Dictionary mapping sorted relative POSIX paths to hex SHA-256 digests.
    """
    directory = Path(weights_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Weights directory does not exist: {directory}")

    hashes: dict[str, str] = {}
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue
        if extensions is not None and file_path.suffix.lower() not in extensions:
            continue
        rel_path = file_path.relative_to(directory).as_posix()
        hashes[rel_path] = compute_file_sha256(file_path)
    return hashes


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load YAML configs. Install it with: pip install pyyaml"
        ) from exc

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}.")
    return data


def save_json(data: Any, path: str | Path) -> Path:
    """Serialize ``data`` to formatted JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return out_path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries, skipping blank lines."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_no} of {path}, got {type(obj).__name__}."
                )
            rows.append(obj)
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Write an iterable of dictionaries to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return out_path


def get_hardware_summary() -> dict[str, Any]:
    """Collect host and GPU hardware details safely (works on CPU-only machines)."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpu_count": 0,
        "gpu_model": "none",
        "gpus": [],
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            gpus = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            info["gpu_count"] = count
            info["gpu_model"] = gpus[0]["name"] if gpus else "unknown"
            info["gpus"] = gpus
    except ImportError:
        info["torch_version"] = None
        info["cuda_version"] = None
    return info
