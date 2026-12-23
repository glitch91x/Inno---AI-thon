"""Prompt construction, answer extraction, and majority voting utilities.

Competition constraint:
    Functions in this module MUST NOT read, classify, or parse puzzle text.
    `build_chat_prompt` only inserts the raw puzzle string into a fixed chat
    template, and `extract_answer` only slices after the last ``ANSWER:`` line
    in the model's generated output.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

ANSWER_MARKER = "ANSWER:"

SYSTEM_PROMPT = (
    "You are a careful logical reasoning assistant. "
    "Solve the puzzle step by step, showing concise and clear deductions. "
    "End your response with a final line in the exact format:\n"
    "ANSWER: <final answer>"
)


def build_messages(
    puzzle: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages containing only the system instruction and raw puzzle."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": puzzle},
    ]


def build_training_messages(
    puzzle: str,
    response: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages for supervised fine-tuning (SFT)."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": puzzle},
        {"role": "assistant", "content": response},
    ]


def _apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
) -> str:
    """Apply a tokenizer chat template while handling version-specific kwargs."""
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking

    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        try:
            return tokenizer.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            # Older/non-Qwen3 tokenizers may not accept enable_thinking.
            template_kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(messages, **template_kwargs)

    # Fallback plain-text formatting for tokenizers without a chat template.
    parts = [f"{msg['role'].upper()}: {msg['content']}" for msg in messages]
    if add_generation_prompt:
        parts.append("ASSISTANT:")
    return "\n\n".join(parts)


def build_chat_prompt(
    puzzle: str,
    tokenizer: Any,
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Render the raw puzzle string into the model's chat prompt string.

    The puzzle text is never inspected, classified, or modified.
    """
    messages = build_messages(puzzle=puzzle, system_prompt=system_prompt)
    return _apply_chat_template_safe(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def format_training_example(
    puzzle: str,
    response: str,
    tokenizer: Any,
    *,
    enable_thinking: bool | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Render a full (system, user, assistant) chat example for SFT."""
    messages = build_training_messages(
        puzzle=puzzle,
        response=response,
        system_prompt=system_prompt,
    )
    return _apply_chat_template_safe(
        tokenizer,
        messages,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )


def extract_answer(text: str) -> str | None:
    """Extract the answer text after the last ``ANSWER:`` up to end of line.

    Returns ``None`` if no ``ANSWER:`` marker is found or if the trailing
    content on that line is empty after stripping whitespace.
    """
    if not text:
        return None
    idx = text.rfind(ANSWER_MARKER)
    if idx == -1:
        return None
    after = text[idx + len(ANSWER_MARKER) :]
    lines = after.splitlines()
    line = lines[0] if lines else ""
    cleaned = line.strip()
    return cleaned if cleaned else None


def majority_vote(
    answers: Sequence[str | None],
    key_fn: Callable[[str], str] | None = None,
) -> str | None:
    """Select the majority answer across multiple extracted ``ANSWER:`` strings.

    Args:
        answers: Sequence of extracted answers (may include ``None``).
        key_fn: Optional canonicalization function applied only to extracted
            answer strings for vote bucketing. Defaults to ``str.strip().lower()``.

    Returns:
        The winning raw answer string (most frequent surface form in the winning
        bucket, ties broken deterministically by earliest appearance), or
        ``None`` if no valid answer was extracted.
    """
    canonicalize = key_fn if key_fn is not None else (lambda s: s.strip().lower())

    bucket_counts: Counter[str] = Counter()
    bucket_first_idx: dict[str, int] = {}
    bucket_surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
    surface_first_idx: dict[tuple[str, str], int] = {}

    for idx, raw in enumerate(answers):
        if raw is None:
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        key = canonicalize(stripped)
        bucket_counts[key] += 1
        bucket_first_idx.setdefault(key, idx)
        bucket_surface_counts[key][stripped] += 1
        surface_first_idx.setdefault((key, stripped), idx)

    if not bucket_counts:
        return None

    winning_key = min(
        bucket_counts.keys(),
        key=lambda k: (-bucket_counts[k], bucket_first_idx[k]),
    )
    winning_surfaces = bucket_surface_counts[winning_key]
    return min(
        winning_surfaces.keys(),
        key=lambda s: (-winning_surfaces[s], surface_first_idx[(winning_key, s)]),
    )
