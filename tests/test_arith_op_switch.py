from __future__ import annotations

import random

from src.datasets.arith_op_switch.evaluate import evaluate_batch, exact_match, parse_answer
from src.datasets.arith_op_switch.generator import (
    PAIR_BY_QUERY,
    VALID_QUERY_STRINGS,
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
    post_meta = PAIR_BY_QUERY[sample["post_query"]]
    assert sample["task_version"] == "arith_op_switch_v1"
    assert sample["gold_answer"] == post_meta["mul_mod_10"]
    assert sample["cf_answer"] == post_meta["add_mod_10"]
    assert sample["gold_answer"] != sample["cf_answer"]
    assert sample["controls"]["same_rule_answer"] == sample["cf_answer"]


def test_valid_pairs_filter_same_answer_cases():
    assert VALID_QUERY_STRINGS
    for query in VALID_QUERY_STRINGS:
        meta = PAIR_BY_QUERY[query]
        assert meta["add_mod_10"] != meta["mul_mod_10"]


def test_exhaustive_support_matches_pair_square():
    dataset = generate_exhaustive_dataset(seed=42)
    assert len(dataset) == len(VALID_QUERY_STRINGS) ** 2
    assert estimate_unique_support_size() == len(VALID_QUERY_STRINGS) ** 2


def test_disjoint_split_has_no_unique_overlap():
    train_data, test_data, meta = generate_disjoint_random_train_test(
        train_total_samples=900,
        test_samples=90,
        split_seed=42,
    )
    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    assert len(train_data) == 900
    assert len(test_data) == 90
    assert train_keys.isdisjoint(test_keys)
    assert meta["overlap_unique_samples"] == 0


def test_compute_token_positions_reuses_ruleswitch_markers():
    tokenizer = DummyTokenizer()
    sample = generate_sample(random.Random(3), sample_index=0, dataset_seed=3)
    positions = compute_token_positions(sample["prompt"], tokenizer)
    assert positions["active_rule_switch"] == sample["prompt"].find("Active rule: Rule 2")
    assert positions["post_query_input"] == sample["prompt"].rfind("Input:")
    assert positions["answer_start"] == sample["prompt"].rfind("Output:")


def test_parse_and_evaluate_batch_handle_digits():
    assert parse_answer("7") == "7"
    assert parse_answer("The answer is 4.") == "4"
    assert exact_match("2", "2")
    result = evaluate_batch(["7", "4", "unclear"], ["7", "4", "9"])
    assert result["exact_match"] == 2 / 3
