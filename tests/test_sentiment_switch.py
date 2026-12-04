from __future__ import annotations

import random

from src.datasets.sentiment_switch.evaluate import evaluate_batch, exact_match, parse_answer
from src.datasets.sentiment_switch.generator import (
    GRADE_RULE,
    STAR_RULE,
    VALID_OUTPUT_SYMBOLS,
    WORD_TO_BIN,
    compute_token_positions,
    estimate_unique_support_size,
    generate_disjoint_random_train_test,
    generate_exhaustive_dataset,
    generate_sample,
    stable_sample_key,
)


class DummyTokenizer:
    chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_offsets_mapping=False):
        encoding = {"input_ids": list(range(len(text)))}
        if return_offsets_mapping:
            encoding["offset_mapping"] = [(idx, idx + 1) for idx in range(len(text))]
        return encoding


def test_generate_sample_core_fields():
    sample = generate_sample(random.Random(42), sample_index=0, dataset_seed=42)
    assert sample["task_version"] == "sentiment_switch_v1"
    assert sample["gold_answer"] in {"A", "B", "C", "D", "E"}
    assert sample["cf_answer"] in {"1", "2", "3", "4", "5"}
    assert sample["controls"]["same_rule_answer"] == sample["cf_answer"]
    assert sample["pre_answer"] == STAR_RULE[sample["pre_query_bin"]]
    assert sample["gold_answer"] == GRADE_RULE[sample["post_query_bin"]]


def test_prompt_structure_matches_v22_layout():
    sample = generate_sample(random.Random(7), sample_index=0, dataset_seed=7)
    prompt = sample["prompt"]
    assert prompt.find("Rule 1:") < prompt.find("Rule 2:") < prompt.find("Input:")
    assert "Active rule: Rule 2" in prompt
    assert prompt.count("Input:") == 2


def test_exhaustive_support_size_is_400():
    dataset = generate_exhaustive_dataset(seed=42)
    assert len(dataset) == 400
    assert estimate_unique_support_size() == 400


def test_disjoint_split_supports_train_repeats_without_overlap():
    train_data, test_data, meta = generate_disjoint_random_train_test(
        train_total_samples=1000,
        test_samples=90,
        split_seed=42,
    )
    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    assert len(train_data) == 1000
    assert len(test_data) == 90
    assert train_keys.isdisjoint(test_keys)
    assert meta["overlap_unique_samples"] == 0
    assert meta["mode"] == "disjoint_support_with_train_repeats"


def test_compute_token_positions_reuses_ruleswitch_markers():
    tokenizer = DummyTokenizer()
    sample = generate_sample(random.Random(3), sample_index=0, dataset_seed=3)
    positions = compute_token_positions(sample["prompt"], tokenizer)
    assert positions["active_rule_switch"] == sample["prompt"].find("Active rule: Rule 2")
    assert positions["post_query_input"] == sample["prompt"].rfind("Input:")
    assert positions["answer_start"] == sample["prompt"].rfind("Output:")
    assert positions["answer_onset"] == positions["answer_start"]


def test_parse_and_evaluate_batch_handle_digits_and_letters():
    assert parse_answer("A because it is very positive.") == "A"
    assert parse_answer("4") == "4"
    assert exact_match("D", "D")
    result = evaluate_batch(["A", "3", "unclear"], ["A", "3", "B"])
    assert result["exact_match"] == 2 / 3
    assert set(VALID_OUTPUT_SYMBOLS) == {"1", "2", "3", "4", "5", "A", "B", "C", "D", "E"}


def test_word_metadata_is_consistent():
    sample = generate_sample(random.Random(99), sample_index=0, dataset_seed=99)
    assert WORD_TO_BIN[sample["pre_query_word"]] == sample["pre_query_bin"]
    assert WORD_TO_BIN[sample["post_query_word"]] == sample["post_query_bin"]
