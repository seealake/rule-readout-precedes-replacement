"""Evaluation utilities for the naturalistic IOI dataset."""

from __future__ import annotations

import re

from src.datasets.ioi.generator import NAMES


def parse_answer(text: str, valid_symbols: set[str] | None = None) -> str:
    """Extract the first valid name from generated text."""

    names = set(valid_symbols or NAMES)
    if not names:
        return ""

    canonical = {name.lower(): name for name in names}
    ordered = sorted(canonical, key=len, reverse=True)
    stripped = text.strip()
    if not stripped:
        return ""

    pattern = re.compile(
        r"(?<![A-Za-z])(" + "|".join(re.escape(name) for name in ordered) + r")(?![A-Za-z])",
        flags=re.IGNORECASE,
    )
    match = pattern.search(stripped)
    if match is not None:
        return canonical[match.group(1).lower()]

    lowered = stripped.lower()
    for name in ordered:
        if lowered.startswith(name):
            return canonical[name]

    return ""


def exact_match(predicted_text: str, expected: str, valid_symbols: set[str] | None = None) -> bool:
    return parse_answer(predicted_text, valid_symbols=valid_symbols) == expected


def evaluate_batch(
    predictions: list[str],
    targets: list[str],
    valid_symbols: set[str] | None = None,
) -> dict[str, float | int | list[str]]:
    n = len(targets)
    if n == 0:
        return {"exact_match": 0.0, "n_samples": 0, "parsed_outputs": []}

    parsed = [parse_answer(prediction, valid_symbols=valid_symbols) for prediction in predictions]
    exact = sum(1 for pred, gold in zip(parsed, targets) if pred == gold) / n
    return {
        "exact_match": exact,
        "n_samples": n,
        "parsed_outputs": parsed,
    }
