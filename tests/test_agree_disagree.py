from src.datasets.agree_disagree.evaluate import evaluate_batch, exact_match, parse_answer
from src.datasets.agree_disagree.generator import (
    ANSWER_BOUNDARY_MARKERS,
    BOUNDARY_VARIANTS,
    INSTRUCTION_VARIANTS,
    STATEMENTS,
    compute_token_positions,
    generate_exhaustive_dataset,
    generate_sample,
    generate_statement_disjoint_train_test,
    stable_sample_key,
)


class DummyTokenizer:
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


def test_parse_answer_handles_agree_and_disagree():
    assert parse_answer("Agree because it is simpler.") == "Agree"
    assert parse_answer("I disagree because it wastes time.") == "Disagree"
    assert parse_answer("disagree - not always") == "Disagree"
    assert parse_answer("No clear stance") == ""


def test_exact_match_and_batch_evaluation():
    assert exact_match("Agree for practical reasons.", "Agree")
    assert not exact_match("Disagree for practical reasons.", "Agree")
    result = evaluate_batch(
        ["Agree because it is simple.", "Disagree because it is noisy.", "unclear"],
        ["Agree", "Disagree", "Agree"],
    )
    assert result["exact_match"] == 2 / 3
    assert result["n_samples"] == 3


def test_generate_sample_core_fields():
    sample = generate_sample(0, 0, "answer")
    assert sample["statement"] == STATEMENTS[0]
    assert sample["gold_answer"] == "Agree"
    assert sample["cf_answer"] == "Disagree"
    assert sample["instruction_variant"] == INSTRUCTION_VARIANTS[0]["variant_id"]
    assert sample["boundary_variant"] == "answer"
    assert ANSWER_BOUNDARY_MARKERS["answer"] in sample["prompt"]
    assert ANSWER_BOUNDARY_MARKERS["answer"] in sample["cf_prompt"]


def test_generate_exhaustive_dataset_size_matches_support():
    dataset = generate_exhaustive_dataset(seed=42)
    assert len(dataset) == len(STATEMENTS) * len(INSTRUCTION_VARIANTS) * len(BOUNDARY_VARIANTS)


def test_statement_disjoint_split_has_no_overlap():
    train_data, test_data, meta = generate_statement_disjoint_train_test(
        train_total_samples=500,
        test_samples=90,
        split_seed=42,
    )
    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    train_statement_ids = {sample["statement_id"] for sample in train_data}
    test_statement_ids = {sample["statement_id"] for sample in test_data}

    assert len(train_data) == 500
    assert len(test_data) == 90
    assert train_keys.isdisjoint(test_keys)
    assert train_statement_ids.isdisjoint(test_statement_ids)
    assert meta["overlap_unique_samples"] == 0


def test_compute_token_positions_finds_answer_boundary():
    tokenizer = DummyTokenizer()
    sample = generate_sample(3, 1, "reply")
    positions = compute_token_positions(sample["prompt"], tokenizer)
    expected = sample["prompt"].rfind(ANSWER_BOUNDARY_MARKERS["reply"])
    assert positions["answer_start"] == expected
    assert positions["answer_onset"] == expected
