"""Evaluation helpers for structured format switching."""

from __future__ import annotations

import json
import re
from typing import Any

import yaml


JSON_FORMAT = "json"
YAML_FORMAT = "yaml"


def strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        body = lines[1:-1]
        if body and re.fullmatch(r"[A-Za-z0-9_+-]+", body[0].strip()):
            body = body[1:]
        return "\n".join(body).strip()
    return stripped


def _extract_json_candidate(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text.strip()


def _extract_yaml_candidate(text: str) -> str:
    lines = text.splitlines()
    start_index = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if ":" in stripped:
            start_index = index
            break
    candidate = "\n".join(lines[start_index:]).strip()
    return candidate


def detect_format(text: str) -> str | None:
    stripped = strip_markdown_fences(text)
    if not stripped:
        return None
    candidate = stripped.lstrip()
    if candidate.startswith("{"):
        return JSON_FORMAT
    first_line = candidate.splitlines()[0].strip()
    if ":" in first_line and not first_line.startswith("{"):
        return YAML_FORMAT
    return None


def parse_structured_output(text: str) -> dict[str, Any]:
    stripped = strip_markdown_fences(text)
    candidate = stripped.lstrip()
    if candidate.startswith("{"):
        detected_format = JSON_FORMAT
    elif candidate:
        first_line = candidate.splitlines()[0].strip()
        detected_format = YAML_FORMAT if (":" in first_line and not first_line.startswith("{")) else None
    else:
        detected_format = None
    if detected_format == JSON_FORMAT:
        candidate = _extract_json_candidate(stripped)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return {
                "parseable": False,
                "detected_format": JSON_FORMAT,
                "parsed": None,
                "candidate_text": candidate,
            }
        return {
            "parseable": isinstance(parsed, dict),
            "detected_format": JSON_FORMAT,
            "parsed": parsed if isinstance(parsed, dict) else None,
            "candidate_text": candidate,
        }

    if detected_format == YAML_FORMAT:
        candidate = _extract_yaml_candidate(stripped)
        try:
            parsed = yaml.safe_load(candidate)
        except yaml.YAMLError:
            return {
                "parseable": False,
                "detected_format": YAML_FORMAT,
                "parsed": None,
                "candidate_text": candidate,
            }
        return {
            "parseable": isinstance(parsed, dict),
            "detected_format": YAML_FORMAT,
            "parsed": parsed if isinstance(parsed, dict) else None,
            "candidate_text": candidate,
        }

    return {
        "parseable": False,
        "detected_format": None,
        "parsed": None,
        "candidate_text": stripped,
    }


def _normalize_scalar(field_name: str, value: Any) -> Any:
    if field_name == "age":
        if isinstance(value, bool):
            raise ValueError("age cannot be boolean")
        if isinstance(value, (int, float)):
            return int(value)
        return int(float(str(value).strip().strip('"').strip("'")))

    if field_name == "price":
        if isinstance(value, bool):
            raise ValueError("price cannot be boolean")
        if isinstance(value, (int, float)):
            return round(float(value), 2)
        text = str(value).strip().strip('"').strip("'")
        text = text.replace("$", "")
        return round(float(text), 2)

    if field_name == "participants" and isinstance(value, list):
        return " and ".join(str(item).strip() for item in value)

    return str(value).strip().strip('"').strip("'")


def normalize_record(expected_record: dict[str, Any], parsed_record: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(parsed_record, dict):
        return None
    expected_keys = list(expected_record.keys())
    if set(parsed_record.keys()) != set(expected_keys):
        return None
    normalized = {}
    for key in expected_keys:
        try:
            normalized[key] = _normalize_scalar(key, parsed_record[key])
        except (TypeError, ValueError):
            return None
    return normalized


def _normalize_expected(expected_record: dict[str, Any]) -> dict[str, Any]:
    return {key: _normalize_scalar(key, value) for key, value in expected_record.items()}


def evaluate_prediction(
    prediction_text: str,
    *,
    expected_record: dict[str, Any],
    expected_format: str,
) -> dict[str, Any]:
    parsed = parse_structured_output(prediction_text)
    normalized_expected = _normalize_expected(expected_record)
    normalized_parsed = normalize_record(expected_record, parsed["parsed"]) if parsed["parseable"] else None
    format_match = parsed["detected_format"] == expected_format
    schema_correct = normalized_parsed == normalized_expected if normalized_parsed is not None else False
    return {
        "detected_format": parsed["detected_format"],
        "parseable": bool(parsed["parseable"]),
        "format_match": bool(format_match),
        "schema_correct": bool(schema_correct),
        "exact_match": bool(parsed["parseable"] and format_match and schema_correct),
        "candidate_text": parsed["candidate_text"],
        "parsed": parsed["parsed"],
        "normalized_parsed": normalized_parsed,
        "normalized_expected": normalized_expected,
    }


def evaluate_batch(
    predictions: list[str],
    dataset: list[dict[str, Any]],
    *,
    prompt_key: str,
) -> dict[str, Any]:
    if len(predictions) != len(dataset):
        raise ValueError("predictions and dataset must have the same length")

    rows = []
    for sample, prediction in zip(dataset, predictions):
        if prompt_key == "prompt":
            expected_format = sample["base_format"]
            expected_record = sample["expected_record"]
        elif prompt_key == "cf_prompt":
            expected_format = sample["counterfactual_format"]
            expected_record = sample["expected_record"]
        else:
            raise ValueError(f"Unsupported prompt_key: {prompt_key}")
        evaluation = evaluate_prediction(
            prediction,
            expected_record=expected_record,
            expected_format=expected_format,
        )
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "schema_name": sample["schema_name"],
                "expected_format": expected_format,
                "prediction": prediction,
                **{key: value for key, value in evaluation.items() if key != "parsed"},
            }
        )

    total = len(rows)
    exact_matches = sum(1 for row in rows if row["exact_match"])
    parseable = sum(1 for row in rows if row["parseable"])
    format_matches = sum(1 for row in rows if row["format_match"])
    schema_correct = sum(1 for row in rows if row["schema_correct"])
    return {
        "n_total": total,
        "exact_match": exact_matches / total if total else 0.0,
        "parseable_rate": parseable / total if total else 0.0,
        "format_match_rate": format_matches / total if total else 0.0,
        "schema_correct_rate": schema_correct / total if total else 0.0,
        "sample_rows": rows,
    }
