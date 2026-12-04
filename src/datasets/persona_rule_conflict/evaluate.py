"""Evaluation helpers for persona-rule-conflict control-state prompts."""

from __future__ import annotations

from typing import Any

from src.datasets.ruleswitch.evaluate import evaluate_batch as _evaluate_batch
from src.datasets.ruleswitch.evaluate import exact_match as _exact_match
from src.datasets.ruleswitch.evaluate import parse_answer as _parse_answer

from .generator import VALID_OUTPUT_SYMBOLS


def parse_answer(text: str, valid_symbols: set[str] | None = None) -> str:
    resolved = set(VALID_OUTPUT_SYMBOLS) if valid_symbols is None else valid_symbols
    return _parse_answer(text, valid_symbols=resolved)


def exact_match(predicted_text: str, expected: str, valid_symbols: set[str] | None = None) -> bool:
    resolved = set(VALID_OUTPUT_SYMBOLS) if valid_symbols is None else valid_symbols
    return _exact_match(predicted_text, expected, valid_symbols=resolved)


def evaluate_batch(
    predictions: list[str],
    targets: list[str],
    valid_symbols: set[str] | None = None,
) -> dict[str, Any]:
    resolved = set(VALID_OUTPUT_SYMBOLS) if valid_symbols is None else valid_symbols
    return _evaluate_batch(predictions, targets, valid_symbols=resolved)
