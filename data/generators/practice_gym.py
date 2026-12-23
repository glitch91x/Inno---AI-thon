"""Generate a local practice JSONL dataset using ``reasoning-gym``.

This allows end-to-end testing of SFT training, weight merging, offline
inference, scoring, and error analysis before the official starter kit is
released.

Example:
    python -m data.generators.practice_gym \
        --output data/synthetic/practice_dev.jsonl \
        --size-per-family 50 \
        --seed 42
"""

from __future__ import annotations

import argparse
from typing import Any

from src.prompting import ANSWER_MARKER
from src.utils import get_logger, write_jsonl

DEFAULT_DATASETS = (
    "chain_sum",
    "leg_counting",
    "propositional_logic",
    "calendar_arithmetic",
    "syllogism",
)

logger = get_logger(__name__)


def _format_solution(entry: dict[str, Any], answer: str) -> str:
    """Build a starter step-by-step response ending with ``ANSWER: <answer>``."""
    raw_solution = entry.get("solution")
    if isinstance(raw_solution, str) and raw_solution.strip():
        text = raw_solution.strip()
        if ANSWER_MARKER not in text:
            text = f"{text}\n{ANSWER_MARKER} {answer}"
        return text

    metadata = entry.get("metadata")
    if isinstance(metadata, dict) and metadata.get("steps"):
        steps = metadata["steps"]
        if isinstance(steps, list):
            joined = "\n".join(str(s) for s in steps)
            return f"{joined}\n{ANSWER_MARKER} {answer}"

    return (
        "Work through the problem carefully using the given constraints and verify the result.\n"
        f"{ANSWER_MARKER} {answer}"
    )


def generate_practice_dataset(
    datasets: list[str],
    size_per_family: int,
    seed: int,
    split: str = "seen",
) -> list[dict[str, Any]]:
    """Generate practice puzzles across the requested ``reasoning-gym`` families."""
    try:
        import reasoning_gym
    except ImportError as exc:
        raise RuntimeError(
            "The 'reasoning-gym' package is required for practice_gym.py. "
            "Install it with: pip install reasoning-gym"
        ) from exc

    records: list[dict[str, Any]] = []
    for offset, name in enumerate(datasets):
        family = name.strip()
        if not family:
            continue
        family_seed = seed + offset * 1009
        logger.info("Generating %d items for family '%s' (seed=%d)", size_per_family, family, family_seed)
        ds = reasoning_gym.create_dataset(family, seed=family_seed, size=size_per_family)
        for idx in range(len(ds)):
            entry = dict(ds[idx])
            question = str(entry["question"])
            answer = str(entry["answer"]).strip()
            records.append(
                {
                    "id": f"{family}_{idx:05d}",
                    "family": family,
                    "split": split,
                    "question": question,
                    "answer": answer,
                    "solution": _format_solution(entry, answer),
                }
            )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a practice JSONL dataset using reasoning-gym."
    )
    parser.add_argument(
        "--output",
        default="data/synthetic/practice_dev.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated list of reasoning-gym dataset names.",
    )
    parser.add_argument(
        "--size-per-family",
        type=int,
        default=50,
        help="Number of examples to generate per dataset family.",
    )
    parser.add_argument(
        "--split",
        default="seen",
        help="Split label stored in each record (e.g. seen, harder, unseen).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not datasets:
        raise ValueError("At least one dataset name must be provided via --datasets.")
    if args.size_per_family < 1:
        raise ValueError("--size-per-family must be >= 1.")

    records = generate_practice_dataset(
        datasets=datasets,
        size_per_family=args.size_per_family,
        seed=args.seed,
        split=args.split,
    )
    out_path = write_jsonl(records, args.output)
    logger.info("Wrote %d practice puzzles to %s", len(records), out_path)


if __name__ == "__main__":
    main()
