
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kit.evaluate import extract_answer, normalize_answer

# ---------------- CONFIGURATION ----------------

MODEL = "qwen/qwen3-32b"
BASE_URL = "https://openrouter.ai/api/v1"

# Explicit paths: never auto-discover a training file.
DATA_PATH = ROOT / "teacher_source_filtered.jsonl"
OUT_PATH = ROOT / "teacher_cot_filtered.jsonl"

STUDENT_TOKENIZER_NAME = "Qwen/Qwen3-1.7B"

MAX_SOLUTION_TOKENS = 500
API_MAX_TOKENS = 650
TEMPERATURE = 0.2
SEED = 42

TARGET_COUNTS = {
    "blood": 480,
    "direction": 480,
    "coding": 480,
    "scheduling": 480,
    "arith": 280,
    "calendar": 280,
}

ALLOWED_DIFFICULTIES = {1, 2}

SYSTEM = """
You are an expert tutor solving logic and aptitude problems.

Write a concise, student-facing explanation that teaches the key
reasoning steps. Explain the relevant deductions clearly without
unnecessary repetition. Do not provide private internal reasoning
or use <think> tags.

End with exactly one final line:
ANSWER: <final_answer>
""".strip()


# ---------------- HELPERS ----------------

def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                )
    return rows


def final_answer_line(solution):
    lines = [x.strip() for x in solution.splitlines() if x.strip()]
    if not lines:
        return None

    match = re.fullmatch(r"ANSWER:\s*(.+)", lines[-1], flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def clean_solution(text):
    if not text:
        return ""

    # Never use a hidden reasoning field as a substitute for the
    # teacher's student-facing answer.
    text = re.sub(
        r"<think>.*?</think>", "", text,
        flags=re.DOTALL | re.IGNORECASE
    )
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def answer_matches(solution, gold, answer_type):
    final_line = final_answer_line(solution)
    if not final_line:
        return False

    extracted = extract_answer(solution)
    if extracted is None:
        extracted = final_line

    try:
        predicted = normalize_answer(extracted, answer_type)
        expected = normalize_answer(gold, answer_type)
        return bool(predicted) and predicted == expected
    except Exception:
        return False


def call_teacher(client, question):
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                ],
                temperature=TEMPERATURE,
                max_tokens=API_MAX_TOKENS,
            )

            content = response.choices[0].message.content or ""
            return clean_solution(content)

        except Exception as exc:
            wait = 4 * (2 ** attempt)
            print(
                f"\nAPI error ({attempt + 1}/4): {exc}\n"
                f"Retrying in {wait} seconds..."
            )
            time.sleep(wait)

    return ""


def validate_existing(source_by_question, tokenizer):
    """
    Keep only existing rows that:
    - correspond to the approved source,
    - have matching metadata and gold answer,
    - contain a valid final answer,
    - fit the student token budget.
    """
    valid = []
    seen = set()
    counts = collections.Counter()

    if not OUT_PATH.exists():
        return valid, seen, counts

    for row in read_jsonl(OUT_PATH):
        question = row.get("question", "")
        source = source_by_question.get(question)

        if source is None or question in seen:
            continue

        family = source["family"]
        answer_type = source["answer_type"]
        solution = row.get("solution", "")

        if family not in TARGET_COUNTS:
            continue

        if row.get("family") != family:
            continue

        if row.get("difficulty") != source["difficulty"]:
            continue

        if row.get("answer_type") != answer_type:
            continue

        if row.get("answer") != source["answer"]:
            continue

        if not answer_matches(solution, source["answer"], answer_type):
            continue

        if len(tokenizer.encode(
            solution, add_special_tokens=False
        )) > MAX_SOLUTION_TOKENS:
            continue

        if counts[family] >= TARGET_COUNTS[family]:
            continue

        valid.append({
            "question": question,
            "solution": solution,
            "answer": source["answer"],
            "answer_type": answer_type,
            "family": family,
            "difficulty": source["difficulty"],
        })

        seen.add(question)
        counts[family] += 1

    # Rewrite the output with only validated rows.
    temp_path = OUT_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        for row in valid:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    os.replace(temp_path, OUT_PATH)

    return valid, seen, counts


# ---------------- MAIN ----------------

def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Required filtered source not found: {DATA_PATH}"
        )

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is missing in this terminal."
        )

    print("Loading filtered source...")
    source_rows = read_jsonl(DATA_PATH)

    source_by_question = {}
    candidates = collections.defaultdict(list)

    for row in source_rows:
        family = row.get("family")
        difficulty = row.get("difficulty")
        question = row.get("question", "")

        if family not in TARGET_COUNTS:
            raise ValueError(f"Unexpected family in filtered source: {family}")

        if difficulty not in ALLOWED_DIFFICULTIES:
            raise ValueError(f"Unexpected difficulty in filtered source: {difficulty}")

        if not question or not row.get("answer") or not row.get("answer_type"):
            raise ValueError("Source row is missing required fields.")

        if question in source_by_question:
            continue

        source_by_question[question] = row
        candidates[family].append(row)

    print(f"Source rows: {len(source_by_question)}")

    for family, target in TARGET_COUNTS.items():
        available = len(candidates[family])
        print(f"{family}: {available} available; target {target}")
        if available < target:
            raise ValueError(f"Not enough source questions for {family}")

    print(f"\nLoading tokenizer: {STUDENT_TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_TOKENIZER_NAME)

    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    _, seen, counts = validate_existing(source_by_question, tokenizer)

    print("\nValidated existing progress:")
    print(dict(counts))
    print(f"Total valid existing rows: {len(seen)}")

    # Shuffle within each family so source ordering cannot bias the batch.
    rng = random.Random(SEED)
    for family in TARGET_COUNTS:
        rng.shuffle(candidates[family])

    positions = collections.Counter()
    saved_this_run = 0
    rejected = collections.Counter()

    total_target = sum(TARGET_COUNTS.values())

    with OUT_PATH.open("a", encoding="utf-8") as fout:
        progress = tqdm(total=total_target, initial=len(seen),
                        desc="Verified teacher CoT")

        try:
            while any(
                counts[f] < TARGET_COUNTS[f]
                for f in TARGET_COUNTS
            ):
                made_progress = False

                # Round-robin family selection keeps the dataset balanced.
                for family, target in TARGET_COUNTS.items():
                    if counts[family] >= target:
                        continue

                    pool = candidates[family]

                    while positions[family] < len(pool):
                        row = pool[positions[family]]
                        positions[family] += 1

                        question = row["question"]
                        if question in seen:
                            continue

                        made_progress = True
                        solution = call_teacher(client, question)

                        if not solution:
                            rejected["empty"] += 1
                            break

                        token_count = len(
                            tokenizer.encode(
                                solution, add_special_tokens=False
                            )
                        )

                        if token_count > MAX_SOLUTION_TOKENS:
                            rejected["too_long"] += 1
                            break

                        if not answer_matches(
                            solution, row["answer"], row["answer_type"]
                        ):
                            rejected["wrong_answer_or_format"] += 1
                            break

                        output_row = {
                            "question": question,
                            "solution": solution,
                            "answer": row["answer"],
                            "answer_type": row["answer_type"],
                            "family": family,
                            "difficulty": row["difficulty"],
                        }

                        fout.write(
                            json.dumps(output_row, ensure_ascii=False) + "\n"
                        )
                        fout.flush()

                        seen.add(question)
                        counts[family] += 1
                        saved_this_run += 1
                        progress.update(1)
                        progress.set_postfix(
                            family=family,
                            rejected=sum(rejected.values())
                        )

                        break

                if not made_progress:
                    break

        finally:
            progress.close()

    print("\n========== GENERATION SUMMARY ==========")
    print(f"Total valid rows: {len(seen)} / {total_target}")
    print(f"New rows this run: {saved_this_run}")
    print("Family counts:", dict(counts))
    print("Rejections:", dict(rejected))
    print("Output:", OUT_PATH)


if __name__ == "__main__":
    main()
