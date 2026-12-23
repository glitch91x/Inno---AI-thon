"""Per-family error, format-failure, and token-length analysis.

Example:
    python eval/error_analysis.py \
        --gold data/synthetic/practice_dev.jsonl \
        --generations out/generations.jsonl \
        --output out/error_analysis.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

from eval.score import normalize_answer
from src.prompting import extract_answer
from src.utils import get_logger, read_jsonl, save_json

logger = get_logger(__name__)


def analyze_generations(
    gold_rows: list[dict[str, Any]],
    gen_rows: list[dict[str, Any]],
    *,
    show_errors: int = 3,
) -> dict[str, Any]:
    """Summarize accuracy, format-failure rate, and token usage per puzzle family."""
    gen_by_id = {str(row["id"]): row for row in gen_rows}

    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "correct": 0,
            "missing_prediction": 0,
            "sample_count": 0,
            "sample_format_failures": 0,
            "total_tokens": 0,
            "errors": [],
        }
    )

    overall_count = 0
    overall_correct = 0
    overall_sample_count = 0
    overall_sample_format_failures = 0
    overall_total_tokens = 0

    for row in gold_rows:
        item_id = str(row["id"])
        family = str(row.get("family", "unknown"))
        gold_raw = str(row.get("answer", ""))
        gold_norm = normalize_answer(gold_raw)

        bucket = stats[family]
        bucket["count"] += 1
        overall_count += 1

        gen = gen_by_id.get(item_id)
        if gen is None:
            bucket["missing_prediction"] += 1
            if len(bucket["errors"]) < show_errors:
                bucket["errors"].append(
                    {"id": item_id, "reason": "missing_generation", "gold": gold_raw, "pred": ""}
                )
            continue

        pred_raw = str(gen.get("prediction", ""))
        pred_norm = normalize_answer(pred_raw)
        is_correct = bool(gold_norm) and (pred_norm == gold_norm)
        if is_correct:
            bucket["correct"] += 1
            overall_correct += 1
        elif not pred_raw.strip():
            bucket["missing_prediction"] += 1

        samples = gen.get("samples", [])
        if isinstance(samples, list) and samples:
            for sample in samples:
                text = str(sample.get("text", ""))
                extracted = sample.get("extracted_answer")
                if extracted is None:
                    extracted = extract_answer(text)
                num_tokens = int(sample.get("num_tokens", 0))

                bucket["sample_count"] += 1
                overall_sample_count += 1
                bucket["total_tokens"] += num_tokens
                overall_total_tokens += num_tokens

                if extracted is None or not str(extracted).strip():
                    bucket["sample_format_failures"] += 1
                    overall_sample_format_failures += 1
        else:
            num_tokens = int(gen.get("total_generated_tokens", 0))
            bucket["total_tokens"] += num_tokens
            overall_total_tokens += num_tokens

        if not is_correct and len(bucket["errors"]) < show_errors:
            bucket["errors"].append(
                {
                    "id": item_id,
                    "reason": "format_failure" if not pred_raw.strip() else "wrong_answer",
                    "gold": gold_raw,
                    "pred": pred_raw,
                }
            )

    family_summary: dict[str, dict[str, Any]] = {}
    for family in sorted(stats):
        b = stats[family]
        count = b["count"]
        s_count = b["sample_count"]
        family_summary[family] = {
            "count": count,
            "correct": b["correct"],
            "accuracy": round(b["correct"] / count, 6) if count else 0.0,
            "puzzle_format_failure_rate": round(b["missing_prediction"] / count, 6) if count else 0.0,
            "sample_count": s_count,
            "sample_format_failures": b["sample_format_failures"],
            "sample_format_failure_rate": round(b["sample_format_failures"] / s_count, 6)
            if s_count
            else 0.0,
            "avg_tokens_per_puzzle": round(b["total_tokens"] / count, 2) if count else 0.0,
            "avg_tokens_per_sample": round(b["total_tokens"] / s_count, 2) if s_count else 0.0,
            "sample_errors": b["errors"],
        }

    return {
        "overall": {
            "count": overall_count,
            "correct": overall_correct,
            "accuracy": round(overall_correct / overall_count, 6) if overall_count else 0.0,
            "sample_count": overall_sample_count,
            "sample_format_failures": overall_sample_format_failures,
            "sample_format_failure_rate": (
                round(overall_sample_format_failures / overall_sample_count, 6)
                if overall_sample_count
                else 0.0
            ),
            "avg_tokens_per_puzzle": (
                round(overall_total_tokens / overall_count, 2) if overall_count else 0.0
            ),
            "avg_tokens_per_sample": (
                round(overall_total_tokens / overall_sample_count, 2) if overall_sample_count else 0.0
            ),
        },
        "families": family_summary,
    }


def _print_report(report: dict[str, Any], show_errors: int) -> None:
    ov = report["overall"]
    print(
        f"Overall | n={ov['count']} | acc={ov['accuracy']:.4f} "
        f"| fmt_fail={ov['sample_format_failure_rate']:.4f} "
        f"| avg_tok/sample={ov['avg_tokens_per_sample']:.1f}"
    )
    print("\nPer-family breakdown:")
    header = f"  {'family':28s} {'n':>5s} {'acc':>7s} {'fmt_fail':>9s} {'avg_tok':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for family, s in report["families"].items():
        print(
            f"  {family:28s} {s['count']:5d} {s['accuracy']:7.4f} "
            f"{s['sample_format_failure_rate']:9.4f} {s['avg_tokens_per_sample']:8.1f}"
        )
        if show_errors > 0 and s["sample_errors"]:
            for err in s["sample_errors"]:
                print(
                    f"      - {err['id']} [{err['reason']}] "
                    f"gold={err['gold']!r} pred={err['pred']!r}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze per-family accuracy, format failures, and token lengths."
    )
    parser.add_argument("--gold", required=True, help="Path to gold JSONL file.")
    parser.add_argument("--generations", required=True, help="Path to generations.jsonl.")
    parser.add_argument("--output", default=None, help="Optional path to save JSON analysis.")
    parser.add_argument(
        "--show-errors",
        type=int,
        default=3,
        help="Number of example errors to retain/display per family.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_rows = read_jsonl(args.gold)
    gen_rows = read_jsonl(args.generations)
    report = analyze_generations(gold_rows, gen_rows, show_errors=max(0, args.show_errors))
    _print_report(report, show_errors=max(0, args.show_errors))
    if args.output:
        out_path = save_json(report, args.output)
        logger.info("Saved error analysis report to %s", out_path)


if __name__ == "__main__":
    main()
