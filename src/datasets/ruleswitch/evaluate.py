"""Evaluation utilities for single-token symbolic rule-switching tasks."""

from __future__ import annotations

import re
from typing import Any

OUTPUT_SYMBOLS = {"X", "Y", "Z"}


def parse_answer(text: str, valid_symbols: set[str] | None = None) -> str:
    """Parse the model's answer from generated text.

    Extracts the first valid output symbol token (X, Y, or Z by default).
    Prefer standalone token matches, then fall back to a prefix/character scan.
    """
    if valid_symbols is None:
        valid_symbols = OUTPUT_SYMBOLS

    stripped = text.strip()
    if not stripped:
        return ""

    ordered_symbols = sorted(
        (symbol for symbol in valid_symbols if symbol),
        key=lambda symbol: (-len(symbol), symbol),
    )
    if not ordered_symbols:
        return ""

    token_pattern = re.compile(
        r"(?<![A-Za-z0-9])(" + "|".join(re.escape(symbol) for symbol in ordered_symbols) + r")(?![A-Za-z0-9])"
    )
    match = token_pattern.search(stripped)
    if match is not None:
        return match.group(1)

    for symbol in ordered_symbols:
        if stripped.startswith(symbol):
            return symbol

    for ch in stripped:
        if ch in valid_symbols:
            return ch
    return ""


def exact_match(predicted_text: str, expected: str, valid_symbols: set[str] | None = None) -> bool:
    """Check if parsed prediction matches expected answer."""
    parsed = parse_answer(predicted_text, valid_symbols)
    return parsed == expected


def evaluate_batch(
    predictions: list[str],
    targets: list[str],
    valid_symbols: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a batch of predictions.

    Args:
        predictions: Raw model output strings
        targets: Expected single-symbol answers (e.g. "X", "Y", "Z")
    """
    if len(predictions) != len(targets):
        raise ValueError(f"predictions ({len(predictions)}) and targets ({len(targets)}) must have the same length")
    n = len(targets)
    if n == 0:
        return {"exact_match": 0.0, "n_samples": 0, "parsed_outputs": []}

    parsed = [parse_answer(p, valid_symbols) for p in predictions]
    em = sum(1 for p, t in zip(parsed, targets) if p == t) / n

    return {
        "exact_match": em,
        "n_samples": n,
        "parsed_outputs": parsed,
    }
