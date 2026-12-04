"""Sentiment label-switch dataset."""

from .evaluate import evaluate_batch, exact_match, parse_answer
from .generator import (
    GRADE_RULE,
    SENTIMENT_BINS,
    STAR_RULE,
    TASK_VERSION,
    VALID_OUTPUT_SYMBOLS,
    WORD_TO_BIN,
    WORDS_BY_BIN,
    compute_token_positions,
    estimate_unique_support_size,
    generate_dataset,
    generate_disjoint_random_train_test,
    generate_exhaustive_dataset,
    generate_sample,
    stable_sample_key,
)

__all__ = [
    "GRADE_RULE",
    "SENTIMENT_BINS",
    "STAR_RULE",
    "TASK_VERSION",
    "VALID_OUTPUT_SYMBOLS",
    "WORD_TO_BIN",
    "WORDS_BY_BIN",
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
