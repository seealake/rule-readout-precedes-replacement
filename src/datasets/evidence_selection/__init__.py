"""Evidence-selection control-state dataset."""

from .evaluate import evaluate_batch, exact_match, parse_answer
from .generator import (
    FACT_SPECS,
    SCENE_NOTES,
    TASK_FAMILY,
    TASK_VERSION,
    VALID_OUTPUT_SYMBOLS,
    compute_token_positions,
    estimate_unique_support_size,
    generate_dataset,
    generate_disjoint_random_train_test,
    generate_exhaustive_dataset,
    generate_sample,
    stable_sample_key,
)

__all__ = [
    "FACT_SPECS",
    "SCENE_NOTES",
    "TASK_FAMILY",
    "TASK_VERSION",
    "VALID_OUTPUT_SYMBOLS",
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
