"""Local evaluation script implementing Appendix A answer normalization.

Objective metric:
    Weighted geometric mean: ``seen^0.3 * harder^0.3 * unseen^0.4``

Example:
    python eval/score.py \
        --gold data/synthetic/practice_dev.jsonl \
        --predictions out/predictions.csv \
        --output out/scores.json
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.utils import get_logger, read_jsonl, save_json

logger = get_logger(__name__)

SPLIT_WEIGHTS: dict[str, float] = {
    "seen": 0.3,
    "harder": 0.3,
    "unseen": 0.4,
}

# Common units stripped when directly following a numeric answer.
_UNIT_PATTERN = re.compile(
    r"""
    ^
    (?:[$€£¥₹]\s*)?
    (?P<number>[+-]?(?:\d+(?:\.\d+)?|\.\d+))
    \s*
    (?:
        %|percent|pct|
        degrees?|deg|°|
        mm|cm|m|km|in|inch(?:es)?|ft|feet|foot|yd|yards?|mi|miles?|
        mg|g|kg|lb|lbs|oz|tons?|
        ml|l|liters?|litres?|gal|gallons?|
        ms|s|sec|seconds?|min|mins|minutes?|hr|hrs|hours?|days?|weeks?|months?|years?|
        dollars?|usd|euros?|eur|pounds?|gbp|rupees?|inr|rs\.?|
        m/s|km/h|mph|hz|khz|mhz|ghz|w|kw|mw|j|kj|cal|kcal|
        units?|items?|people|persons?|seats?|ways?|steps?|apples?|coins?|legs?
    )\.?
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)

_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?]+$")
_SURROUNDING_QUOTES_RE = re.compile(r"""^["'“”‘’`]+|["'“”‘’`]+$""")
_CURRENCY_PREFIX_RE = re.compile(r"^[$€£¥₹]\s*(?=[+-]?(?:\d|\.\d))")


def normalize_answer(text: str | None) -> str:
    """Normalize an extracted answer according to Appendix A.

    Ignores:
        - letter case
        - surrounding quotes and markdown wrappers (``**``, ``__``, ``*``, ``_``, `` ` ``)
        - trailing punctuation
        - leading articles (``a``, ``an``, ``the``)
        - thousands separators inside numbers (e.g. ``1,200`` -> ``1200``)
        - common trailing units / currency symbols on numbers (e.g. ``42 km`` -> ``42``)
    """
    if text is None:
        return ""

    s = str(text).strip()
    if not s:
        return ""

    # Iteratively peel surrounding markdown tokens and quotes.
    prev = None
    while s != prev:
        prev = s
        s = s.strip()
        for wrapper in ("**", "__", "``"):
            if len(s) >= 2 * len(wrapper) and s.startswith(wrapper) and s.endswith(wrapper):
                s = s[len(wrapper) : -len(wrapper)].strip()
        for wrapper in ("*", "_", "`"):
            if len(s) >= 2 and s.startswith(wrapper) and s.endswith(wrapper):
                s = s[1:-1].strip()
        s = _SURROUNDING_QUOTES_RE.sub("", s).strip()

    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    s = _TRAILING_PUNCT_RE.sub("", s).strip()
    s = _LEADING_ARTICLE_RE.sub("", s).strip()

    # Remove thousands separators (repeated for numbers like 1,234,567).
    prev = None
    while s != prev:
        prev = s
        s = _THOUSANDS_RE.sub("", s)

    # Strip leading currency symbols on numeric answers.
    s = _CURRENCY_PREFIX_RE.sub("", s).strip()

    # Strip common trailing units on numeric answers.
    unit_match = _UNIT_PATTERN.match(s)
    if unit_match:
        s = unit_match.group("number")

    # Normalize trivial decimal representation (e.g. "42.0" -> "42").
    if re.fullmatch(r"[+-]?\d+\.0+", s):
        s = s.split(".", 1)[0]

    s = _TRAILING_PUNCT_RE.sub("", s).strip()
    return s


def load_predictions(path: str | Path) -> dict[str, str]:
    """Load predictions from either ``predictions.csv`` or ``generations.jsonl``."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return {str(row["id"]): str(row.get("prediction", "")) for row in read_jsonl(p)}

    preds: dict[str, str] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            preds[str(row["id"])] = str(row.get("prediction", ""))
    return preds


def compute_weighted_geometric_mean(
    split_accuracies: dict[str, float],
    weights: dict[str, float] = SPLIT_WEIGHTS,
) -> float | None:
    """Compute ``seen^0.3 * harder^0.3 * unseen^0.4`` when all splits are present."""
    if not all(split in split_accuracies for split in weights):
        return None
    product = 1.0
    for split, weight in weights.items():
        acc = split_accuracies[split]
        if acc <= 0.0:
            return 0.0
        product *= acc**weight
    return product


def score_predictions(
    gold_rows: list[dict[str, Any]],
    predictions: dict[str, str],
) -> dict[str, Any]:
    """Evaluate predictions against gold rows using Appendix A normalization."""
    family_totals: dict[str, int] = defaultdict(int)
    family_correct: dict[str, int] = defaultdict(int)
    split_totals: dict[str, int] = defaultdict(int)
    split_correct: dict[str, int] = defaultdict(int)

    total = 0
    correct = 0
    missing = 0

    for row in gold_rows:
        item_id = str(row["id"])
        family = str(row.get("family", "unknown"))
        split = str(row.get("split", "unknown"))
        gold_norm = normalize_answer(row.get("answer", ""))

        if item_id not in predictions:
            missing += 1
            pred_norm = ""
        else:
            pred_norm = normalize_answer(predictions[item_id])

        is_correct = bool(gold_norm) and (pred_norm == gold_norm)
        total += 1
        family_totals[family] += 1
        split_totals[split] += 1
        if is_correct:
            correct += 1
            family_correct[family] += 1
            split_correct[split] += 1

    family_accuracy = {
        fam: round(family_correct[fam] / family_totals[fam], 6)
        for fam in sorted(family_totals)
    }
    split_accuracy = {
        sp: round(split_correct[sp] / split_totals[sp], 6)
        for sp in sorted(split_totals)
    }
    wgm = compute_weighted_geometric_mean(split_accuracy)

    return {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "overall_accuracy": round(correct / total, 6) if total else 0.0,
        "weighted_geometric_mean": round(wgm, 6) if wgm is not None else None,
        "split_weights": SPLIT_WEIGHTS,
        "split_counts": dict(sorted(split_totals.items())),
        "split_accuracy": split_accuracy,
        "family_counts": dict(sorted(family_totals.items())),
        "family_accuracy": family_accuracy,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"Overall accuracy: {report['overall_accuracy']:.4f} ({report['correct']}/{report['total']})")
    if report["missing_predictions"]:
        print(f"Missing predictions: {report['missing_predictions']}")

    wgm = report["weighted_geometric_mean"]
    if wgm is not None:
        print(f"Weighted geometric mean (seen^0.3 * harder^0.3 * unseen^0.4): {wgm:.4f}")
    else:
        print("Weighted geometric mean: N/A (requires all three splits: seen, harder, unseen)")

    print("\nSplit accuracy:")
    for split, acc in report["split_accuracy"].items():
        print(f"  {split:16s}: {acc:.4f} (n={report['split_counts'][split]})")

    print("\nFamily accuracy:")
    for family, acc in report["family_accuracy"].items():
        print(f"  {family:28s}: {acc:.4f} (n={report['family_counts'][family]})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score predictions using Appendix A normalization and weighted geometric mean."
    )
    parser.add_argument("--gold", required=True, help="Path to gold JSONL file.")
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions.csv or generations.jsonl.",
    )
    parser.add_argument("--output", default=None, help="Optional path to save JSON report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_rows = read_jsonl(args.gold)
    predictions = load_predictions(args.predictions)
    report = score_predictions(gold_rows, predictions)
    _print_summary(report)
    if args.output:
        out_path = save_json(report, args.output)
        logger.info("Saved score report to %s", out_path)


if __name__ == "__main__":
    main()
