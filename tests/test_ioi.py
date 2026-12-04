from src.datasets.ioi.evaluate import evaluate_batch, exact_match, parse_answer
from src.datasets.ioi.generator import (
    NAMES,
    compute_token_positions,
    generate_disjoint_random_train_test,
    generate_sample,
    stable_sample_key,
)

import random


class DummyTokenizer:
    chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert not tokenize
        return messages[0]["content"]

    def __call__(self, text, return_offsets_mapping=False):
        encoding = {
            "input_ids": list(range(len(text))),
        }
        if return_offsets_mapping:
            encoding["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return encoding


def test_generate_sample_core_fields():
    sample = generate_sample(random.Random(42), sample_index=0, dataset_seed=42)
    assert sample["gold_answer"] == sample["recipient"]
    assert sample["cf_answer"] == sample["sender"]
    assert sample["gold_answer"] in NAMES
    assert sample["cf_answer"] in NAMES
    assert sample["gold_answer"] != sample["cf_answer"]
    assert "Answer:" in sample["prompt"]
    assert "Answer:" in sample["cf_prompt"]


def test_disjoint_random_split_has_no_overlap():
    train_data, test_data, meta = generate_disjoint_random_train_test(
        train_total_samples=128,
        test_samples=64,
        split_seed=42,
    )
    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}

    assert len(train_data) == 128
    assert len(test_data) == 64
    assert train_keys.isdisjoint(test_keys)
    assert meta["overlap_unique_samples"] == 0


def test_compute_token_positions_finds_answer_boundary():
    tokenizer = DummyTokenizer()
    sample = generate_sample(random.Random(7), sample_index=0, dataset_seed=7)
    positions = compute_token_positions(sample["prompt"], tokenizer)
    expected = sample["prompt"].rfind("Answer:")
    assert positions["answer_start"] == expected
    assert positions["answer_onset"] == expected


def test_parse_answer_matches_name_tokens():
    assert parse_answer("Bob received it.") == "Bob"
    assert parse_answer("The answer is maya.") == "Maya"
    assert parse_answer("No clear answer.") == ""
    assert exact_match("Emma", "Emma")


def test_evaluate_batch_uses_name_parser():
    result = evaluate_batch(
        ["Alice took it.", "Bob received it.", "unclear"],
        ["Alice", "Bob", "Carol"],
    )
    assert result["exact_match"] == 2 / 3
    assert result["n_samples"] == 3
