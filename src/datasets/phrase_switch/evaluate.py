"""Multi-token phrase match evaluation for phrase-switch task."""

from __future__ import annotations

from typing import Any


def parse_phrase(text: str, valid_symbols: list[str] | None = None) -> str:
    """Parse a generated text to extract the output phrase.

    Tries to match against known valid phrases. Falls back to the
    first 2-3 words of the generated text.
    """
    text = text.strip().rstrip(".").strip()
    if not text:
        return ""

    # Exact match against valid symbols (case-insensitive)
    text_lower = text.lower()
    if valid_symbols:
        for phrase in sorted((p for p in valid_symbols if p), key=lambda p: (-len(p), p)):
            if text_lower.startswith(phrase.lower()):
                return phrase

    # Fallback: return first 2-3 words
    words = text.split()
    return " ".join(words[:3]).lower()


def evaluate_batch(
    predictions: list[str],
    gold_answers: list[str],
    valid_symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a batch of predictions against gold multi-token answers."""
    if len(predictions) != len(gold_answers):
        raise ValueError(
            f"predictions ({len(predictions)}) and gold_answers ({len(gold_answers)}) must have the same length"
        )
    n = len(predictions)
    if n == 0:
        return {"exact_match": 0.0, "n_samples": 0, "parsed": [], "matches": []}

    parsed = [parse_phrase(pred, valid_symbols) for pred in predictions]
    matches = [p.lower() == g.lower() for p, g in zip(parsed, gold_answers)]
    return {
        "exact_match": float(sum(matches) / n),
        "n_samples": n,
        "parsed": parsed,
        "matches": matches,
    }
