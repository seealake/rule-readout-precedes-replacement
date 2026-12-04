"""Evaluation helpers for natural-language agree/disagree outputs."""

from __future__ import annotations

import re

VALID_LABELS = {"Agree", "Disagree"}


def _canonical_label(label: str, valid_symbols: set[str]) -> str:
    for candidate in sorted(valid_symbols):
        if candidate.casefold() == label.casefold():
            return candidate
    return ""


def parse_answer(text: str, valid_symbols: set[str] | None = None) -> str:
    if valid_symbols is None:
        valid_symbols = VALID_LABELS

    stripped = text.strip()
    if not stripped:
        return ""

    ordered_patterns = [
        (re.compile(r"\bi\s+disagree\b", flags=re.IGNORECASE), "Disagree"),
        (re.compile(r"\bdisagree\b", flags=re.IGNORECASE), "Disagree"),
        (re.compile(r"\bi\s+agree\b", flags=re.IGNORECASE), "Agree"),
        (re.compile(r"\bagree\b", flags=re.IGNORECASE), "Agree"),
    ]
    for pattern, label in ordered_patterns:
        canonical = _canonical_label(label, valid_symbols)
        if canonical and pattern.search(stripped):
            return canonical

    return ""


def exact_match(predicted_text: str, expected: str, valid_symbols: set[str] | None = None) -> bool:
    return parse_answer(predicted_text, valid_symbols=valid_symbols) == expected


def evaluate_batch(
    predictions: list[str],
    targets: list[str],
    valid_symbols: set[str] | None = None,
) -> dict[str, float | int | list[str]]:
    if len(predictions) != len(targets):
        raise ValueError(f"predictions ({len(predictions)}) and targets ({len(targets)}) must have the same length")
    n = len(targets)
    if n == 0:
        return {"exact_match": 0.0, "n_samples": 0, "parsed_outputs": []}

    parsed = [parse_answer(prediction, valid_symbols=valid_symbols) for prediction in predictions]
    exact = sum(1 for prediction, target in zip(parsed, targets) if prediction == target) / n
    return {
        "exact_match": exact,
        "n_samples": n,
        "parsed_outputs": parsed,
    }
