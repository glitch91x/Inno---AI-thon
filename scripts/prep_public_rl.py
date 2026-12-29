
import json
import hashlib
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "public_rl_prompts.jsonl"
MANIFEST = ROOT / "public_rl_manifest.json"

DATASET = "openai/gsm8k"
CONFIG = "main"
SPLIT = "train"
LICENSE = "MIT"
URL = "https://huggingface.co/datasets/openai/gsm8k"
LIMIT = 1500


def main():
    print(f"Loading {DATASET}, {CONFIG}, {SPLIT}...")
    dataset = load_dataset(DATASET, CONFIG, split=SPLIT)

    rows = []

    for example in dataset:
        if len(rows) >= LIMIT:
            break

        answer = example["answer"].split("####")[-1].strip()
        answer = answer.replace(",", "")

        if not answer.lstrip("-").isdigit():
            continue

        rows.append({
            "question": (
                example["question"].strip()
                + " Answer with just the integer."
            ),
            "answer": answer,
            "answer_type": "integer",
            "family": "public_math",
        })

    if len(rows) < LIMIT:
        raise RuntimeError(f"Only obtained {len(rows)} valid prompts.")

    with OUTPUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()

    manifest = {
        "dataset": DATASET,
        "configuration": CONFIG,
        "split": SPLIT,
        "dataset_url": URL,
        "license": LICENSE,
        "license_evidence": URL,
        "selected_rows": len(rows),
        "selection": "First 1500 valid integer-answer examples in source order",
        "output": OUTPUT.name,
        "sha256": digest,
        "note": "Dataset revision not pinned; source split is train."
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print(f"Saved {len(rows)} prompts.")
    print(f"SHA256: {digest}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
