"""Scaffold for harder synthetic puzzle families with verified traces.

This module is strictly for generating **training and local validation data**.
Nothing in ``solve.py`` may import or call generators or solvers from here.

Example:
    python -m data.generators.harder_families \
        --output data/synthetic/harder_dev.jsonl \
        --count 50 \
        --seed 42
"""

from __future__ import annotations

import argparse
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.prompting import ANSWER_MARKER, extract_answer
from src.utils import get_logger, write_jsonl

logger = get_logger(__name__)

_NAMES_POOL = (
    "Aarav",
    "Diya",
    "Kabir",
    "Meera",
    "Rohan",
    "Sana",
    "Vikram",
    "Zoya",
    "Anaya",
    "Dev",
    "Isha",
    "Neel",
    "Priya",
    "Tara",
    "Yash",
    "Nikhil",
)

_ORDINALS = {
    1: "immediately",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
}


class BasePuzzleGenerator(ABC):
    """Abstract base class for procedural puzzle generators with verification."""

    family_name: str = "base"
    split: str = "harder"

    @abstractmethod
    def generate_one(self, rng: random.Random, index: int) -> dict[str, Any]:
        """Generate a single puzzle dictionary with question, answer, and solution."""

    @abstractmethod
    def verify(self, sample: dict[str, Any]) -> bool:
        """Independently verify puzzle uniqueness/consistency and trace answer."""

    def generate(
        self,
        count: int,
        seed: int = 42,
        max_attempts_per_item: int = 25,
    ) -> list[dict[str, Any]]:
        """Generate ``count`` verified puzzles deterministically."""
        rng = random.Random(seed)
        records: list[dict[str, Any]] = []

        for idx in range(count):
            for _attempt in range(max_attempts_per_item):
                sample = self.generate_one(rng, idx)
                sample.setdefault("id", f"{self.family_name}_{idx:05d}")
                sample.setdefault("family", self.family_name)
                sample.setdefault("split", self.split)
                if self.verify(sample) and extract_answer(sample["solution"]) == str(
                    sample["answer"]
                ):
                    records.append(sample)
                    break
            else:
                raise RuntimeError(
                    f"Failed to generate verified sample {idx} for '{self.family_name}' "
                    f"after {max_attempts_per_item} attempts."
                )
        return records


@dataclass(frozen=True)
class SeatingClue:
    """Structured clue for an 8-person mixed North/South linear seating puzzle."""

    kind: str
    args: tuple[Any, ...]
    text: str

    def is_consistent(self, pos: dict[str, int], facing: dict[str, str], n: int) -> bool:
        """Check whether this clue is consistent with a (possibly partial) assignment."""
        kind = self.kind
        args = self.args

        if kind == "at_seat":
            person, seat_idx = args
            return person not in pos or pos[person] == seat_idx

        if kind == "facing":
            person, direction = args
            return person not in facing or facing[person] == direction

        if kind == "at_end":
            (person,) = args
            return person not in pos or pos[person] in (0, n - 1)

        if kind == "not_at_end":
            (person,) = args
            return person not in pos or (0 < pos[person] < n - 1)

        if kind == "adjacent":
            a, b = args
            if a in pos and b in pos:
                return abs(pos[a] - pos[b]) == 1
            return True

        if kind == "between_count":
            a, b, count = args
            if a in pos and b in pos:
                return abs(pos[a] - pos[b]) - 1 == count
            return True

        if kind == "same_facing":
            a, b, same = args
            if a in facing and b in facing:
                return (facing[a] == facing[b]) == same
            return True

        if kind == "relative":
            a, b, side, dist = args
            # From a North-facing observer:
            #   North-facing person: left = seat - 1, right = seat + 1
            #   South-facing person: left = seat + 1, right = seat - 1
            if b in pos and b in facing:
                step = _dir_step(facing[b], side)
                target = pos[b] + dist * step
                if not (0 <= target < n):
                    return False
                if a in pos:
                    return pos[a] == target
            elif a in pos and b in pos:
                diff = pos[a] - pos[b]
                if abs(diff) != dist:
                    return False
            elif a in pos and b in facing:
                step = _dir_step(facing[b], side)
                target = pos[a] - dist * step
                if not (0 <= target < n):
                    return False
            return True

        raise ValueError(f"Unknown clue kind: {kind}")


def _dir_step(person_facing: str, side: str) -> int:
    """Return index delta (+1 or -1) for one step to ``side`` of ``person_facing``."""
    if person_facing == "N":
        return -1 if side == "left" else 1
    if person_facing == "S":
        return 1 if side == "left" else -1
    raise ValueError(f"Invalid facing direction: {person_facing}")


def _propagate(
    names: list[str],
    clues: list[SeatingClue],
    pos: dict[str, int],
    facing: dict[str, str],
    used_seats: set[int],
    trace: list[str] | None = None,
) -> bool:
    """Apply sound unit propagation until fixpoint; return False on contradiction."""
    n = len(names)
    changed = True
    while changed:
        changed = False
        for clue in clues:
            if not clue.is_consistent(pos, facing, n):
                return False

            kind, args = clue.kind, clue.args
            if kind == "at_seat":
                person, seat_idx = args
                if person not in pos:
                    if seat_idx in used_seats:
                        return False
                    pos[person] = seat_idx
                    used_seats.add(seat_idx)
                    changed = True
                    if trace is not None:
                        trace.append(
                            f"From '{clue.text}', {person} is placed at seat {seat_idx + 1}."
                        )

            elif kind == "facing":
                person, direction = args
                if person not in facing:
                    facing[person] = direction
                    changed = True
                    if trace is not None:
                        dir_word = "North" if direction == "N" else "South"
                        trace.append(f"From '{clue.text}', {person} faces {dir_word}.")

            elif kind == "same_facing":
                a, b, same = args
                if a in facing and b not in facing:
                    inferred = facing[a] if same else ("S" if facing[a] == "N" else "N")
                    facing[b] = inferred
                    changed = True
                    if trace is not None:
                        dir_word = "North" if inferred == "N" else "South"
                        trace.append(f"From '{clue.text}', {b} must face {dir_word}.")
                elif b in facing and a not in facing:
                    inferred = facing[b] if same else ("S" if facing[b] == "N" else "N")
                    facing[a] = inferred
                    changed = True
                    if trace is not None:
                        dir_word = "North" if inferred == "N" else "South"
                        trace.append(f"From '{clue.text}', {a} must face {dir_word}.")

            elif kind == "relative":
                a, b, side, dist = args
                if b in pos and b in facing and a not in pos:
                    target = pos[b] + dist * _dir_step(facing[b], side)
                    if not (0 <= target < n) or target in used_seats:
                        return False
                    pos[a] = target
                    used_seats.add(target)
                    changed = True
                    if trace is not None:
                        trace.append(
                            f"From '{clue.text}', {a} is forced to seat {target + 1}."
                        )
                elif a in pos and b in facing and b not in pos:
                    target = pos[a] - dist * _dir_step(facing[b], side)
                    if not (0 <= target < n) or target in used_seats:
                        return False
                    pos[b] = target
                    used_seats.add(target)
                    changed = True
                    if trace is not None:
                        trace.append(
                            f"From '{clue.text}', {b} is forced to seat {target + 1}."
                        )
                elif a in pos and b in pos and b not in facing:
                    diff = pos[a] - pos[b]
                    if diff == dist * _dir_step("N", side):
                        facing[b] = "N"
                    elif diff == dist * _dir_step("S", side):
                        facing[b] = "S"
                    else:
                        return False
                    changed = True
                    if trace is not None:
                        dir_word = "North" if facing[b] == "N" else "South"
                        trace.append(
                            f"From '{clue.text}' and seats {pos[a] + 1}/{pos[b] + 1}, "
                            f"{b} must face {dir_word}."
                        )

            elif kind == "adjacent":
                a, b = args
                if a in pos and b not in pos:
                    candidates = [
                        s for s in (pos[a] - 1, pos[a] + 1) if 0 <= s < n and s not in used_seats
                    ]
                    if not candidates:
                        return False
                    if len(candidates) == 1:
                        pos[b] = candidates[0]
                        used_seats.add(candidates[0])
                        changed = True
                        if trace is not None:
                            trace.append(
                                f"From '{clue.text}', the only open adjacent seat for {b} is {candidates[0] + 1}."
                            )
                elif b in pos and a not in pos:
                    candidates = [
                        s for s in (pos[b] - 1, pos[b] + 1) if 0 <= s < n and s not in used_seats
                    ]
                    if not candidates:
                        return False
                    if len(candidates) == 1:
                        pos[a] = candidates[0]
                        used_seats.add(candidates[0])
                        changed = True
                        if trace is not None:
                            trace.append(
                                f"From '{clue.text}', the only open adjacent seat for {a} is {candidates[0] + 1}."
                            )

            elif kind == "between_count":
                a, b, count = args
                span = count + 1
                if a in pos and b not in pos:
                    candidates = [
                        s
                        for s in (pos[a] - span, pos[a] + span)
                        if 0 <= s < n and s not in used_seats
                    ]
                    if not candidates:
                        return False
                    if len(candidates) == 1:
                        pos[b] = candidates[0]
                        used_seats.add(candidates[0])
                        changed = True
                        if trace is not None:
                            trace.append(
                                f"From '{clue.text}', the only open seat for {b} is {candidates[0] + 1}."
                            )
                elif b in pos and a not in pos:
                    candidates = [
                        s
                        for s in (pos[b] - span, pos[b] + span)
                        if 0 <= s < n and s not in used_seats
                    ]
                    if not candidates:
                        return False
                    if len(candidates) == 1:
                        pos[a] = candidates[0]
                        used_seats.add(candidates[0])
                        changed = True
                        if trace is not None:
                            trace.append(
                                f"From '{clue.text}', the only open seat for {a} is {candidates[0] + 1}."
                            )

            elif kind == "at_end":
                (person,) = args
                if person not in pos:
                    candidates = [s for s in (0, n - 1) if s not in used_seats]
                    if not candidates:
                        return False
                    if len(candidates) == 1:
                        pos[person] = candidates[0]
                        used_seats.add(candidates[0])
                        changed = True
                        if trace is not None:
                            trace.append(
                                f"From '{clue.text}', the only open end seat for {person} is {candidates[0] + 1}."
                            )

        # Naked single: if only one person lacks a seat, assign the last remaining seat.
        if len(pos) == n - 1 and len(used_seats) == n - 1:
            missing_person = next(p for p in names if p not in pos)
            remaining_seat = next(s for s in range(n) if s not in used_seats)
            pos[missing_person] = remaining_seat
            used_seats.add(remaining_seat)
            changed = True
            if trace is not None:
                trace.append(
                    f"Only {missing_person} remains unseated, so {missing_person} takes seat {remaining_seat + 1}."
                )

    return all(clue.is_consistent(pos, facing, n) for clue in clues)


def _solve_seating(
    names: list[str],
    clues: list[SeatingClue],
    limit: int = 2,
) -> list[tuple[dict[str, int], dict[str, str]]]:
    """Find up to ``limit`` valid (positions, facings) solutions."""
    n = len(names)
    solutions: list[tuple[dict[str, int], dict[str, str]]] = []

    def _possible_seats(person: str, pos: dict[str, int], facing: dict[str, str], used: set[int]) -> list[int]:
        seats = [s for s in range(n) if s not in used]
        valid: list[int] = []
        for s in seats:
            pos[person] = s
            if all(c.is_consistent(pos, facing, n) for c in clues):
                valid.append(s)
            del pos[person]
        return valid

    def backtrack(pos: dict[str, int], facing: dict[str, str], used: set[int]) -> None:
        if len(solutions) >= limit:
            return

        pos_copy = dict(pos)
        facing_copy = dict(facing)
        used_copy = set(used)
        if not _propagate(names, clues, pos_copy, facing_copy, used_copy):
            return

        if len(pos_copy) == n and len(facing_copy) == n:
            solutions.append((pos_copy, facing_copy))
            return

        if len(pos_copy) < n:
            unassigned = [p for p in names if p not in pos_copy]
            best_person = None
            best_domain: list[int] = []
            for p in unassigned:
                dom = _possible_seats(p, pos_copy, facing_copy, used_copy)
                if not dom:
                    return
                if best_person is None or len(dom) < len(best_domain):
                    best_person = p
                    best_domain = dom
            assert best_person is not None
            for s in best_domain:
                pos_copy[best_person] = s
                used_copy.add(s)
                backtrack(pos_copy, facing_copy, used_copy)
                used_copy.remove(s)
                del pos_copy[best_person]
                if len(solutions) >= limit:
                    return
            return

        # All seats assigned; branch on remaining facing directions.
        next_person = next(p for p in names if p not in facing_copy)
        for d in ("N", "S"):
            facing_copy[next_person] = d
            if all(c.is_consistent(pos_copy, facing_copy, n) for c in clues):
                backtrack(pos_copy, facing_copy, used_copy)
            del facing_copy[next_person]
            if len(solutions) >= limit:
                return

    backtrack({}, {}, set())
    return solutions


class LinearSeatingGenerator(BasePuzzleGenerator):
    """Harder 8-person mixed North/South linear seating arrangement generator."""

    family_name = "linear_seating_8_ns"
    split = "harder"
    num_people = 8

    def _build_relative_text(self, a: str, b: str, side: str, dist: int) -> str:
        if dist == 1:
            return f"{a} sits immediately to the {side} of {b}."
        ord_word = _ORDINALS.get(dist, f"{dist}th")
        return f"{a} sits {ord_word} to the {side} of {b}."

    def _make_clue_backbone(
        self,
        rng: random.Random,
        names: list[str],
        true_pos: dict[str, int],
        true_facing: dict[str, str],
    ) -> list[SeatingClue]:
        """Construct a connected set of unambiguous true clues yielding a unique layout."""
        order = list(names)
        rng.shuffle(order)
        clues: list[SeatingClue] = []

        # Anchor one person's seat and facing direction.
        anchor = order[0]
        seat_idx = true_pos[anchor]
        clues.append(
            SeatingClue(
                kind="at_seat",
                args=(anchor, seat_idx),
                text=f"{anchor} sits at seat {seat_idx + 1} from the left end.",
            )
        )
        anchor_dir = true_facing[anchor]
        anchor_dir_word = "North" if anchor_dir == "N" else "South"
        clues.append(
            SeatingClue(
                kind="facing",
                args=(anchor, anchor_dir),
                text=f"{anchor} faces {anchor_dir_word}.",
            )
        )

        # Build a spanning chain of relative and facing clues so every position
        # and facing direction is forced uniquely.
        known = [anchor]
        for nxt in order[1:]:
            prev = rng.choice(known)
            diff = true_pos[nxt] - true_pos[prev]
            dist = abs(diff)
            if 1 <= dist <= 4:
                prev_dir = true_facing[prev]
                side = "right" if diff * _dir_step(prev_dir, "right") > 0 else "left"
                clues.append(
                    SeatingClue(
                        kind="relative",
                        args=(nxt, prev, side, dist),
                        text=self._build_relative_text(nxt, prev, side, dist),
                    )
                )
            else:
                # Use exact between-count clue when distance > 4.
                count = dist - 1
                clues.append(
                    SeatingClue(
                        kind="between_count",
                        args=(nxt, prev, count),
                        text=f"Exactly {count} people sit between {nxt} and {prev}.",
                    )
                )

            same = true_facing[nxt] == true_facing[prev]
            if rng.random() < 0.7:
                rel_word = "same" if same else "opposite"
                clues.append(
                    SeatingClue(
                        kind="same_facing",
                        args=(nxt, prev, same),
                        text=f"{nxt} and {prev} face the {rel_word} direction.",
                    )
                )
            else:
                dir_word = "North" if true_facing[nxt] == "N" else "South"
                clues.append(
                    SeatingClue(
                        kind="facing",
                        args=(nxt, true_facing[nxt]),
                        text=f"{nxt} faces {dir_word}.",
                    )
                )
            known.append(nxt)

        # Ensure uniqueness even if a between_count clue introduced a symmetry.
        safety = 0
        while len(_solve_seating(names, clues, limit=2)) > 1 and safety < 20:
            safety += 1
            a, b = rng.sample(names, 2)
            diff = true_pos[a] - true_pos[b]
            dist = abs(diff)
            if rng.random() < 0.5 and 1 <= dist <= 4:
                side = "right" if diff * _dir_step(true_facing[b], "right") > 0 else "left"
                clue = SeatingClue(
                    kind="relative",
                    args=(a, b, side, dist),
                    text=self._build_relative_text(a, b, side, dist),
                )
            else:
                dir_word = "North" if true_facing[a] == "N" else "South"
                clue = SeatingClue(
                    kind="facing",
                    args=(a, true_facing[a]),
                    text=f"{a} faces {dir_word}.",
                )
            if clue.text not in {c.text for c in clues}:
                clues.append(clue)

        # Lightly prune redundant clues to keep the puzzle crisp and challenging.
        rng.shuffle(clues)
        kept: list[SeatingClue] = []
        for idx, candidate in enumerate(clues):
            trial = kept + clues[idx + 1 :]
            if len(_solve_seating(names, trial, limit=2)) == 1:
                continue
            kept.append(candidate)

        return kept

    def _build_question_and_answer(
        self,
        rng: random.Random,
        names: list[str],
        true_pos: dict[str, int],
        true_facing: dict[str, str],
    ) -> tuple[str, str]:
        seat_to_person = {seat: p for p, seat in true_pos.items()}
        q_type = rng.choice(("seat_lookup", "immediate_left", "extreme_right", "between"))

        if q_type == "seat_lookup":
            target_seat = rng.randint(1, self.num_people - 2)
            return (
                f"Who sits at seat {target_seat + 1} from the left end?",
                seat_to_person[target_seat],
            )
        if q_type == "extreme_right":
            return (
                "Who sits at the extreme right end of the row (seat 8)?",
                seat_to_person[self.num_people - 1],
            )
        if q_type == "between":
            a, b = rng.sample(names, 2)
            count = abs(true_pos[a] - true_pos[b]) - 1
            return (
                f"How many people sit strictly between {a} and {b}?",
                str(count),
            )

        # immediate_left (pick someone whose immediate left seat is in bounds)
        candidates = []
        for p in names:
            left_seat = true_pos[p] + _dir_step(true_facing[p], "left")
            if 0 <= left_seat < self.num_people:
                candidates.append((p, seat_to_person[left_seat]))
        person, left_neighbor = rng.choice(candidates)
        return (f"Who sits immediately to the left of {person}?", left_neighbor)

    def generate_one(self, rng: random.Random, index: int) -> dict[str, Any]:
        names = rng.sample(_NAMES_POOL, self.num_people)
        seat_order = list(names)
        rng.shuffle(seat_order)
        true_pos = {name: i for i, name in enumerate(seat_order)}

        # Ensure a balanced mix of North and South facing people (at least 3 each).
        n_north = rng.randint(3, 5)
        north_set = set(rng.sample(names, n_north))
        true_facing = {name: ("N" if name in north_set else "S") for name in names}

        clues = self._make_clue_backbone(rng, names, true_pos, true_facing)
        question_tail, answer = self._build_question_and_answer(
            rng, names, true_pos, true_facing
        )

        # Replay propagation to emit a factually grounded deduction trace.
        trace_steps: list[str] = []
        solved_pos: dict[str, int] = {}
        solved_facing: dict[str, str] = {}
        used_seats: set[int] = set()
        _propagate(names, clues, solved_pos, solved_facing, used_seats, trace=trace_steps)

        if len(solved_pos) < self.num_people or len(solved_facing) < self.num_people:
            # Record final verified layout if a branching deduction closed the gap.
            trace_steps.append(
                "Checking the remaining consistent seat and facing assignments resolves the unique layout."
            )

        seat_summary = ", ".join(
            f"{i + 1}: {seat_order[i]} ({'N' if true_facing[seat_order[i]] == 'N' else 'S'})"
            for i in range(self.num_people)
        )
        trace_steps.append(f"Final row from left (seat 1) to right (seat 8): {seat_summary}.")
        trace_steps.append(f"Therefore, answering '{question_tail}' gives {answer}.")
        solution = "\n".join(trace_steps) + f"\n{ANSWER_MARKER} {answer}"

        clue_lines = "\n".join(f"- {c.text}" for c in clues)
        prompt = (
            f"Eight people ({', '.join(names)}) are sitting in a straight row of seats "
            f"numbered 1 (extreme left) to {self.num_people} (extreme right). "
            "Some face North (their left is toward seat 1; their right is toward seat 8) "
            "and some face South (their left is toward seat 8; their right is toward seat 1).\n\n"
            f"Clues:\n{clue_lines}\n\n"
            f"Question: {question_tail}"
        )

        return {
            "id": f"{self.family_name}_{index:05d}",
            "family": self.family_name,
            "split": self.split,
            "question": prompt,
            "answer": answer,
            "solution": solution,
            "metadata": {
                "names": names,
                "true_positions": true_pos,
                "true_facing": true_facing,
                "clues": [
                    {"kind": c.kind, "args": list(c.args), "text": c.text}
                    for c in clues
                ],
            },
        }

    def verify(self, sample: dict[str, Any]) -> bool:
        """Verify uniqueness of the clue set and exact agreement with the answer."""
        meta = sample.get("metadata", {})
        names = meta.get("names")
        true_pos = meta.get("true_positions")
        true_facing = meta.get("true_facing")
        raw_clues = meta.get("clues")
        if not (names and true_pos and true_facing and raw_clues):
            return False

        clues = [
            SeatingClue(kind=c["kind"], args=tuple(c["args"]), text=c["text"])
            for c in raw_clues
        ]
        # Every clue must hold on the ground-truth assignment.
        if not all(c.is_consistent(true_pos, true_facing, len(names)) for c in clues):
            return False

        solutions = _solve_seating(names, clues, limit=2)
        if len(solutions) != 1:
            return False

        solved_pos, solved_facing = solutions[0]
        if solved_pos != true_pos or solved_facing != true_facing:
            return False

        return extract_answer(sample["solution"]) == str(sample["answer"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate verified harder synthetic puzzle families."
    )
    parser.add_argument(
        "--output",
        default="data/synthetic/harder_dev.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Number of puzzles to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be >= 1.")

    generator = LinearSeatingGenerator()
    records = generator.generate(count=args.count, seed=args.seed)
    out_path = write_jsonl(records, args.output)
    logger.info(
        "Wrote %d verified '%s' puzzles to %s",
        len(records),
        generator.family_name,
        out_path,
    )


if __name__ == "__main__":
    main()
