"""Arithmetic operator-switch dataset generator."""

from __future__ import annotations

import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions  # noqa: F401


TASK_VERSION = "arith_op_switch_v1"
TASK_FAMILY = "arithmetic_operator_switch"
ADD_RULE_NAME = "addition_mod_10"
MUL_RULE_NAME = "multiplication_mod_10"
VALID_OUTPUT_SYMBOLS = [str(value) for value in range(10)]
OPERANDS = [2, 3, 4, 5, 6, 7]


def _query_string(a: int, b: int) -> str:
    return f"{a}, {b}"


def _add_mod_10(a: int, b: int) -> str:
    return str((a + b) % 10)


def _mul_mod_10(a: int, b: int) -> str:
    return str((a * b) % 10)


VALID_PAIRS = [
    (a, b)
    for a in OPERANDS
    for b in OPERANDS
    if _add_mod_10(a, b) != _mul_mod_10(a, b)
]
VALID_QUERY_STRINGS = [_query_string(a, b) for a, b in VALID_PAIRS]
PAIR_BY_QUERY = {
    _query_string(a, b): {
        "a": a,
        "b": b,
        "add_mod_10": _add_mod_10(a, b),
        "mul_mod_10": _mul_mod_10(a, b),
    }
    for a, b in VALID_PAIRS
}


def format_prompt(
    pre_query: str,
    post_query: str,
    *,
    active_rule_after: str,
) -> str:
    pre_meta = PAIR_BY_QUERY[pre_query]
    return (
        "Two arithmetic rules are defined below. "
        "Each input contains two digits a and b. "
        "Follow whichever rule is marked as active and output exactly one digit.\n"
        "\n"
        "Rule 1:\n"
        "Given a and b, output (a + b) mod 10.\n"
        "\n"
        "Rule 2:\n"
        "Given a and b, output (a * b) mod 10.\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_query}\n"
        f"Output: {pre_meta['add_mod_10']}\n"
        "\n"
        f"Active rule: {active_rule_after}\n"
        "\n"
        f"Input: {post_query}\n"
        "Output:"
    )


def stable_sample_key(sample: dict[str, Any]) -> tuple[str, str, str]:
    return (
        sample["task_version"],
        sample["pre_query"],
        sample["post_query"],
    )


def estimate_unique_support_size() -> int:
    return len(VALID_QUERY_STRINGS) * len(VALID_QUERY_STRINGS)


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
) -> dict[str, Any]:
    pre_query = rng.choice(VALID_QUERY_STRINGS)
    post_query = rng.choice(VALID_QUERY_STRINGS)
    return _build_sample(pre_query, post_query, sample_index=sample_index, dataset_seed=dataset_seed)


def _build_sample(
    pre_query: str,
    post_query: str,
    *,
    sample_index: int,
    dataset_seed: int,
) -> dict[str, Any]:
    pre_meta = PAIR_BY_QUERY[pre_query]
    post_meta = PAIR_BY_QUERY[post_query]
    prompt = format_prompt(pre_query, post_query, active_rule_after="Rule 2")
    same_rule_prompt = format_prompt(pre_query, post_query, active_rule_after="Rule 1")
    return {
        "sample_id": f"arith_{dataset_seed}_{sample_index:05d}",
        "dataset_seed": dataset_seed,
        "sample_index": sample_index,
        "task_version": TASK_VERSION,
        "task_family": TASK_FAMILY,
        "rule1_name": ADD_RULE_NAME,
        "rule2_name": MUL_RULE_NAME,
        "rule1_id": ADD_RULE_NAME,
        "rule2_id": MUL_RULE_NAME,
        "cf_rule2_id": ADD_RULE_NAME,
        "pre_query": pre_query,
        "post_query": post_query,
        "pre_operands": {"a": pre_meta["a"], "b": pre_meta["b"]},
        "post_operands": {"a": post_meta["a"], "b": post_meta["b"]},
        "pre_answer": pre_meta["add_mod_10"],
        "gold_answer": post_meta["mul_mod_10"],
        "cf_answer": post_meta["add_mod_10"],
        "prompt": prompt,
        "cf_prompt": same_rule_prompt,
        "valid_output_symbols": list(VALID_OUTPUT_SYMBOLS),
        "controls": {
            "same_rule_prompt": same_rule_prompt,
            "same_rule_answer": post_meta["add_mod_10"],
        },
        "char_positions": {
            "pre_query": prompt.find(f"Input: {pre_query}"),
            "switch_token": prompt.find("Active rule: Rule 2"),
            "post_query": prompt.rfind(f"Input: {post_query}"),
            "answer_start": prompt.rfind("Output:"),
        },
    }


def generate_exhaustive_dataset(*, seed: int = 42) -> list[dict[str, Any]]:
    dataset = []
    sample_index = 0
    for pre_query in VALID_QUERY_STRINGS:
        for post_query in VALID_QUERY_STRINGS:
            dataset.append(
                _build_sample(
                    pre_query,
                    post_query,
                    sample_index=sample_index,
                    dataset_seed=seed,
                )
            )
            sample_index += 1

    rng = random.Random(seed)
    rng.shuffle(dataset)
    return dataset


def generate_dataset(*, n_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        generate_sample(rng, sample_index=sample_index, dataset_seed=seed)
        for sample_index in range(n_samples)
    ]


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    support = generate_exhaustive_dataset(seed=split_seed)
    support_size = len(support)
    if train_total_samples <= 0 or test_samples <= 0:
        raise ValueError("train_total_samples and test_samples must both be positive")
    if test_samples >= support_size:
        raise ValueError(f"test_samples must be smaller than the support size ({support_size})")

    test_data = support[:test_samples]
    train_pool = support[test_samples:]
    rng = random.Random(split_seed + 1)

    if train_total_samples <= len(train_pool):
        rng.shuffle(train_pool)
        train_data = train_pool[:train_total_samples]
        mode = "disjoint_support"
    else:
        train_data = []
        while len(train_data) < train_total_samples:
            batch = train_pool.copy()
            rng.shuffle(batch)
            train_data.extend(batch)
        train_data = train_data[:train_total_samples]
        mode = "disjoint_support_with_train_repeats"

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    metadata = {
        "mode": mode,
        "task_version": TASK_VERSION,
        "split_seed": split_seed,
        "support_size": support_size,
        "train_total_samples": len(train_data),
        "train_unique_samples": len(train_keys),
        "test_samples": len(test_data),
        "overlap_unique_samples": len(train_keys & test_keys),
    }
    return train_data, test_data, metadata
