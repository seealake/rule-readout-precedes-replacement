"""Structured format switching dataset utilities."""

from .evaluate import evaluate_batch, evaluate_prediction, parse_structured_output
from .generator import (
    SCHEMA_FIELD_ORDER,
    build_expected_record,
    compute_token_positions,
    generate_structswitch_split,
    render_dataset,
    render_json_answer,
    render_prompt,
    render_yaml_answer,
)

__all__ = [
    "SCHEMA_FIELD_ORDER",
    "build_expected_record",
    "compute_token_positions",
    "evaluate_batch",
    "evaluate_prediction",
    "generate_structswitch_split",
    "parse_structured_output",
    "render_dataset",
    "render_json_answer",
    "render_prompt",
    "render_yaml_answer",
]
