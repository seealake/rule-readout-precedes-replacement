"""Sentiment label-switch dataset generator.

This task keeps the prompt structure aligned with ruleswitch v2.2:
both rules are defined upfront, the in-context example is shown under
Rule 1, then the active rule changes before the held-out query.
"""

from __future__ import annotations

import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions  # noqa: F401


TASK_VERSION = "sentiment_switch_v1"
TASK_FAMILY = "sentiment_label_switch"

SENTIMENT_BINS = ["very_pos", "pos", "neutral", "neg", "very_neg"]
SENTIMENT_DISPLAY = {
    "very_pos": "very positive",
    "pos": "positive",
    "neutral": "neutral",
    "neg": "negative",
    "very_neg": "very negative",
}

WORDS_BY_BIN = {
    "very_pos": ["ecstatic", "thrilled", "joyful", "delighted"],
    "pos": ["pleased", "hopeful", "content", "upbeat"],
    "neutral": ["ordinary", "routine", "typical", "average"],
    "neg": ["upset", "worried", "annoyed", "gloomy"],
    "very_neg": ["furious", "miserable", "dreadful", "devastated"],
}

WORD_TO_BIN = {
    word: sentiment_bin
    for sentiment_bin, words in WORDS_BY_BIN.items()
    for word in words
}

STAR_RULE = {
    "very_pos": "5",
    "pos": "4",
    "neutral": "3",
    "neg": "2",
    "very_neg": "1",
}
GRADE_RULE = {
    "very_pos": "A",
    "pos": "B",
    "neutral": "C",
    "neg": "D",
    "very_neg": "E",
}
VALID_OUTPUT_SYMBOLS = ["1", "2", "3", "4", "5", "A", "B", "C", "D", "E"]

ALL_WORDS = [word for sentiment_bin in SENTIMENT_BINS for word in WORDS_BY_BIN[sentiment_bin]]


def _format_rule_block(rule: dict[str, str]) -> str:
    return "\n".join(f"{SENTIMENT_DISPLAY[sentiment_bin]} -> {rule[sentiment_bin]}" for sentiment_bin in SENTIMENT_BINS)


def format_prompt(
    pre_query_word: str,
    post_query_word: str,
    *,
    active_rule_after: str,
) -> str:
    pre_bin = WORD_TO_BIN[pre_query_word]
    pre_answer = STAR_RULE[pre_bin]
    return (
        "Two sentiment-labeling rules are defined below. "
        "Each rule maps a sentiment category to one output label. "
        "Follow whichever rule is marked as active. "
        "Output exactly one label.\n"
        "\n"
        "Rule 1:\n"
        f"{_format_rule_block(STAR_RULE)}\n"
        "\n"
        "Rule 2:\n"
        f"{_format_rule_block(GRADE_RULE)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_query_word}\n"
        f"Output: {pre_answer}\n"
        "\n"
        f"Active rule: {active_rule_after}\n"
        "\n"
        f"Input: {post_query_word}\n"
        "Output:"
    )


def stable_sample_key(sample: dict[str, Any]) -> tuple[str, str, str]:
    return (
        sample["task_version"],
        sample["pre_query_word"],
        sample["post_query_word"],
    )


def estimate_unique_support_size() -> int:
    return len(ALL_WORDS) * len(ALL_WORDS)


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
) -> dict[str, Any]:
    pre_query_word = rng.choice(ALL_WORDS)
    post_query_word = rng.choice(ALL_WORDS)
    return _build_sample(pre_query_word, post_query_word, sample_index=sample_index, dataset_seed=dataset_seed)


def _build_sample(
    pre_query_word: str,
    post_query_word: str,
    *,
    sample_index: int,
    dataset_seed: int,
) -> dict[str, Any]:
    pre_bin = WORD_TO_BIN[pre_query_word]
    post_bin = WORD_TO_BIN[post_query_word]

    prompt = format_prompt(pre_query_word, post_query_word, active_rule_after="Rule 2")
    same_rule_prompt = format_prompt(pre_query_word, post_query_word, active_rule_after="Rule 1")

    return {
        "sample_id": f"sent_{dataset_seed}_{sample_index:05d}",
        "dataset_seed": dataset_seed,
        "sample_index": sample_index,
        "task_version": TASK_VERSION,
        "task_family": TASK_FAMILY,
        "rule1_name": "star",
        "rule2_name": "grade",
        "rule1_id": "star",
        "rule2_id": "grade",
        "cf_rule2_id": "star",
        "pre_query_word": pre_query_word,
        "pre_query_bin": pre_bin,
        "post_query_word": post_query_word,
        "post_query_bin": post_bin,
        "pre_answer": STAR_RULE[pre_bin],
        "gold_answer": GRADE_RULE[post_bin],
        "cf_answer": STAR_RULE[post_bin],
        "prompt": prompt,
        "cf_prompt": same_rule_prompt,
        "valid_output_symbols": list(VALID_OUTPUT_SYMBOLS),
        "controls": {
            "same_rule_prompt": same_rule_prompt,
            "same_rule_answer": STAR_RULE[post_bin],
        },
        "char_positions": {
            "pre_query": prompt.find(f"Input: {pre_query_word}"),
            "switch_token": prompt.find("Active rule: Rule 2"),
            "post_query": prompt.rfind(f"Input: {post_query_word}"),
            "answer_start": prompt.rfind("Output:"),
        },
    }


def generate_exhaustive_dataset(*, seed: int = 42) -> list[dict[str, Any]]:
    dataset = []
    sample_index = 0
    for pre_query_word in ALL_WORDS:
        for post_query_word in ALL_WORDS:
            dataset.append(
                _build_sample(
                    pre_query_word,
                    post_query_word,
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
