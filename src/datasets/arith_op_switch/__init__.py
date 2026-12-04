"""Arithmetic operator-switch dataset."""

from .evaluate import evaluate_batch, exact_match, parse_answer
from .generator import (
    ADD_RULE_NAME,
    MUL_RULE_NAME,
    TASK_VERSION,
    VALID_OUTPUT_SYMBOLS,
    VALID_QUERY_STRINGS,
    compute_token_positions,
    estimate_unique_support_size,
    generate_dataset,
    generate_disjoint_random_train_test,
    generate_exhaustive_dataset,
    generate_sample,
    stable_sample_key,
)

__all__ = [
    "ADD_RULE_NAME",
    "MUL_RULE_NAME",
    "TASK_VERSION",
    "VALID_OUTPUT_SYMBOLS",
    "VALID_QUERY_STRINGS",
    "compute_token_positions",
    "estimate_unique_support_size",
    "evaluate_batch",
    "exact_match",
    "generate_dataset",
    "generate_disjoint_random_train_test",
    "generate_exhaustive_dataset",
    "generate_sample",
    "parse_answer",
    "stable_sample_key",
]
