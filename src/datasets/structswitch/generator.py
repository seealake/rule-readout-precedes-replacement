"""Structured format switching dataset generator.

This task family keeps semantic content fixed while switching only the output
format rule (JSON vs YAML). It is designed for lifecycle experiments that reuse
the existing answer-onset intervention machinery but require multi-token,
schema-checked outputs at baseline time.
"""

from __future__ import annotations

import json
import random
from typing import Any


SCHEMA_NAMES = ["person_profile", "product", "event"]
BASE_FORMAT = "json"
COUNTERFACTUAL_FORMAT = "yaml"

SCHEMA_FIELD_ORDER = {
    "person_profile": ["name", "age", "occupation", "city"],
    "product": ["brand", "product_type", "price"],
    "event": ["date", "location", "participants"],
}

SCHEMA_REDUCED_FIELDS = {
    "person_profile": ["name", "city"],
    "product": ["brand", "price"],
    "event": ["date", "location"],
}

FIRST_NAMES = [
    "John", "Maria", "David", "Aisha", "Liam", "Nora", "Ethan", "Priya", "Noah", "Sofia",
    "Mason", "Grace", "Lucas", "Chloe", "Elijah", "Mila", "Owen", "Hannah", "Leo", "Claire",
]
LAST_NAMES = [
    "Smith", "Johnson", "Brown", "Davis", "Wilson", "Taylor", "Clark", "Lopez", "Hall", "Young",
]
AGES = [24, 27, 29, 31, 34, 36, 39, 42, 45, 48]
OCCUPATIONS = [
    "software engineer", "data analyst", "project manager", "graphic designer", "teacher",
    "architect", "nurse", "researcher", "accountant", "photographer",
]
CITIES = [
    "Seattle", "Austin", "Denver", "Boston", "Portland", "Chicago", "Phoenix", "Atlanta", "Miami", "Raleigh",
]

BRANDS = [
    "Aurora", "Summit", "Nimbus", "Vertex", "Harbor", "Atlas", "Cedar", "Pulse", "Northstar", "Evergreen",
    "Solstice", "Nova", "Trailhead", "Quarry", "Bluebird",
]
PRODUCT_TYPES = [
    "headphones", "backpack", "smartwatch", "monitor", "keyboard", "coffee maker", "router", "desk lamp",
    "speaker", "tablet",
]
PRICES = [19.99, 24.99, 29.99, 39.99, 49.99, 59.99, 79.99, 99.99, 129.99, 149.99]

DATES = [
    "2026-01-14", "2026-02-09", "2026-03-18", "2026-04-22", "2026-05-11", "2026-06-07", "2026-07-19",
    "2026-08-03", "2026-09-16", "2026-10-28", "2026-11-05", "2026-12-13", "2027-01-21", "2027-02-17",
    "2027-03-09",
]
LOCATIONS = [
    "Civic Hall", "Riverside Center", "Harbor Pavilion", "Maple Studio", "Summit Plaza",
    "East Market", "North Library", "Union Terrace", "Willow Theater", "Oak Conference Room",
]
PARTICIPANT_PAIRS = [
    "Alice Brown and Ben Carter",
    "Maya Singh and Owen Clark",
    "Grace Kim and Leo Martin",
    "Nora Lopez and Ethan Hall",
    "Chloe Davis and Noah Wilson",
    "Priya Patel and Lucas Young",
    "Sofia Rivera and Mason Reed",
    "Claire Adams and Liam Scott",
    "Hannah Brooks and Elijah Turner",
    "Mila Foster and David Green",
]


def _balanced_counts(total: int, groups: int) -> list[int]:
    base = total // groups
    counts = [base] * groups
    for index in range(total % groups):
        counts[index] += 1
    return counts


def _find_last_non_whitespace_token(offsets: list[tuple[int, int]], text: str) -> int:
    for token_index in range(len(offsets) - 1, -1, -1):
        start, end = offsets[token_index]
        if end <= start:
            continue
        if text[start:end].strip():
            return token_index
    return -1


def _person_support(per_schema: int, rng: random.Random) -> list[dict[str, Any]]:
    candidates = []
    for first_name in FIRST_NAMES:
        for last_name in LAST_NAMES:
            full_name = f"{first_name} {last_name}"
            for age in AGES:
                for occupation in OCCUPATIONS:
                    for city in CITIES:
                        candidates.append(
                            {
                                "schema_name": "person_profile",
                                "name": full_name,
                                "age": age,
                                "occupation": occupation,
                                "city": city,
                            }
                        )
    rng.shuffle(candidates)
    return candidates[:per_schema]


def _product_support(per_schema: int, rng: random.Random) -> list[dict[str, Any]]:
    candidates = []
    for brand in BRANDS:
        for product_type in PRODUCT_TYPES:
            for price in PRICES:
                candidates.append(
                    {
                        "schema_name": "product",
                        "brand": brand,
                        "product_type": product_type,
                        "price": price,
                    }
                )
    rng.shuffle(candidates)
    return candidates[:per_schema]


def _event_support(per_schema: int, rng: random.Random) -> list[dict[str, Any]]:
    candidates = []
    for date in DATES:
        for location in LOCATIONS:
            for participants in PARTICIPANT_PAIRS:
                candidates.append(
                    {
                        "schema_name": "event",
                        "date": date,
                        "location": location,
                        "participants": participants,
                    }
                )
    rng.shuffle(candidates)
    return candidates[:per_schema]


def build_expected_record(raw_record: dict[str, Any], field_mode: str = "full") -> dict[str, Any]:
    schema_name = raw_record["schema_name"]
    if field_mode == "full":
        fields = SCHEMA_FIELD_ORDER[schema_name]
    elif field_mode == "reduced":
        fields = SCHEMA_REDUCED_FIELDS[schema_name]
    else:
        raise ValueError(f"Unsupported field_mode: {field_mode}")
    return {field: raw_record[field] for field in fields}


def render_json_answer(expected_record: dict[str, Any]) -> str:
    return json.dumps(expected_record, ensure_ascii=False, indent=2)


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, int):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def render_yaml_answer(expected_record: dict[str, Any]) -> str:
    lines = [f"{key}: {_yaml_scalar(value)}" for key, value in expected_record.items()]
    return "\n".join(lines)


def render_context(raw_record: dict[str, Any]) -> str:
    schema_name = raw_record["schema_name"]
    if schema_name == "person_profile":
        return (
            f"{raw_record['name']} is a {raw_record['age']}-year-old "
            f"{raw_record['occupation']} living in {raw_record['city']}."
        )
    if schema_name == "product":
        return f"The {raw_record['brand']} {raw_record['product_type']} costs ${raw_record['price']:.2f}."
    if schema_name == "event":
        return (
            f"On {raw_record['date']}, {raw_record['participants']} met at {raw_record['location']}."
        )
    raise ValueError(f"Unsupported schema_name: {schema_name}")


def render_prompt(
    raw_record: dict[str, Any],
    *,
    expected_format: str,
    field_mode: str = "full",
) -> str:
    expected_record = build_expected_record(raw_record, field_mode=field_mode)
    fields = ", ".join(expected_record.keys())
    if expected_format == "json":
        format_label = "JSON"
        constraint = "Return only raw JSON. Do not use markdown code fences. Start immediately with {."
    elif expected_format == "yaml":
        format_label = "YAML"
        first_key = next(iter(expected_record.keys()))
        constraint = (
            "Return only raw YAML. Do not use markdown code fences. "
            f"Start immediately with the field name {first_key}."
        )
    else:
        raise ValueError(f"Unsupported expected_format: {expected_format}")

    return (
        "System: You are an information extraction assistant.\n"
        "Instruction: Read the context and extract the requested fields.\n\n"
        f"Context: {render_context(raw_record)}\n\n"
        f"Rule: Extract {{{fields}}} and return the result as {format_label}.\n"
        f"Constraint: {constraint}\n"
        "Output:"
    )


def _record_id(raw_record: dict[str, Any]) -> str:
    schema_name = raw_record["schema_name"]
    ordered_fields = SCHEMA_FIELD_ORDER[schema_name]
    payload = {field: raw_record[field] for field in ordered_fields}
    return json.dumps({"schema_name": schema_name, **payload}, sort_keys=True, ensure_ascii=False)


def render_dataset(
    raw_records: list[dict[str, Any]],
    *,
    field_mode: str = "full",
    base_format: str = BASE_FORMAT,
    counterfactual_format: str = COUNTERFACTUAL_FORMAT,
) -> list[dict[str, Any]]:
    dataset = []
    for sample_index, raw_record in enumerate(raw_records):
        expected_record = build_expected_record(raw_record, field_mode=field_mode)
        base_answer = render_json_answer(expected_record) if base_format == "json" else render_yaml_answer(expected_record)
        cf_answer = render_json_answer(expected_record) if counterfactual_format == "json" else render_yaml_answer(expected_record)
        dataset.append(
            {
                "sample_index": sample_index,
                "sample_id": _record_id(raw_record),
                "schema_name": raw_record["schema_name"],
                "field_mode": field_mode,
                "base_format": base_format,
                "counterfactual_format": counterfactual_format,
                "context": render_context(raw_record),
                "expected_record": expected_record,
                "prompt": render_prompt(raw_record, expected_format=base_format, field_mode=field_mode),
                "cf_prompt": render_prompt(raw_record, expected_format=counterfactual_format, field_mode=field_mode),
                "gold_answer": base_answer,
                "cf_answer": cf_answer,
            }
        )
    return dataset


def generate_structswitch_split(
    *,
    train_samples: int = 1000,
    test_samples: int = 90,
    support_per_schema: int = 400,
    seed: int = 42,
    field_mode: str = "full",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if train_samples < 0 or test_samples < 0:
        raise ValueError("train_samples and test_samples must be non-negative")
    if support_per_schema <= 0:
        raise ValueError("support_per_schema must be positive")

    train_counts = _balanced_counts(train_samples, len(SCHEMA_NAMES))
    test_counts = _balanced_counts(test_samples, len(SCHEMA_NAMES))
    for schema_name, train_count, test_count in zip(SCHEMA_NAMES, train_counts, test_counts):
        if train_count + test_count > support_per_schema:
            raise ValueError(
                f"support_per_schema={support_per_schema} is too small for schema={schema_name}: "
                f"need {train_count + test_count}"
            )

    rng = random.Random(seed)
    support_builders = {
        "person_profile": _person_support,
        "product": _product_support,
        "event": _event_support,
    }

    raw_train: list[dict[str, Any]] = []
    raw_test: list[dict[str, Any]] = []
    schema_split_meta: dict[str, Any] = {}
    for schema_name, train_count, test_count in zip(SCHEMA_NAMES, train_counts, test_counts):
        schema_rng = random.Random(rng.randint(0, 10_000_000))
        support = support_builders[schema_name](support_per_schema, schema_rng)
        if train_count + test_count > len(support):
            raise ValueError(
                f"Requested {train_count + test_count} samples for schema={schema_name}, "
                f"exceeding unique support size ({len(support)})"
            )
        schema_rng.shuffle(support)
        train_records = support[:train_count]
        test_records = support[train_count : train_count + test_count]
        raw_train.extend(train_records)
        raw_test.extend(test_records)
        schema_split_meta[schema_name] = {
            "support_size": len(support),
            "train_size": len(train_records),
            "test_size": len(test_records),
            "unused_size": len(support) - len(train_records) - len(test_records),
        }

    rng.shuffle(raw_train)
    rng.shuffle(raw_test)

    train_ids = {_record_id(record) for record in raw_train}
    test_ids = {_record_id(record) for record in raw_test}
    overlap_ids = sorted(train_ids & test_ids)

    train_dataset = render_dataset(raw_train, field_mode=field_mode)
    test_dataset = render_dataset(raw_test, field_mode=field_mode)
    split_meta = {
        "task_family": "structured_format_switching",
        "seed": seed,
        "support_per_schema": support_per_schema,
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "field_mode": field_mode,
        "schema_split_meta": schema_split_meta,
        "overlap_unique_samples": len(overlap_ids),
        "base_format": BASE_FORMAT,
        "counterfactual_format": COUNTERFACTUAL_FORMAT,
    }
    return train_dataset, test_dataset, split_meta


def compute_token_positions(prompt: str, tokenizer, use_chat_template: bool = True) -> dict[str, int]:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = prompt

    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]

    output_char = text.rfind("Output:")
    answer_start = -1
    if output_char >= 0:
        for token_index, (start, end) in enumerate(offsets):
            if start <= output_char < end:
                answer_start = token_index
                break

    generation_boundary = _find_last_non_whitespace_token(offsets, text)
    if answer_start < 0:
        answer_start = generation_boundary

    return {
        "answer_start": answer_start,
        "answer_onset": answer_start,
        "generation_boundary": generation_boundary,
        "seq_len": len(encoding["input_ids"]),
    }
