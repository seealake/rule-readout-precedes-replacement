from __future__ import annotations

from src.datasets.structswitch.evaluate import evaluate_prediction, parse_structured_output
from src.datasets.structswitch.generator import compute_token_positions, generate_structswitch_split


class DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_offsets_mapping=False):
        input_ids = list(range(len(text)))
        if return_offsets_mapping:
            return {
                "input_ids": input_ids,
                "offset_mapping": [(index, index + 1) for index in range(len(text))],
            }
        return {"input_ids": input_ids}


def test_structswitch_split_is_disjoint_and_balanced():
    train_data, test_data, split_meta = generate_structswitch_split(train_samples=30, test_samples=9, support_per_schema=20)

    assert len(train_data) == 30
    assert len(test_data) == 9
    assert split_meta["overlap_unique_samples"] == 0
    assert {sample["schema_name"] for sample in train_data} == {"person_profile", "product", "event"}
    assert {sample["schema_name"] for sample in test_data} == {"person_profile", "product", "event"}


def test_compute_token_positions_uses_last_output_marker():
    tokenizer = DummyTokenizer()
    _, test_data, _ = generate_structswitch_split(train_samples=3, test_samples=3, support_per_schema=5)
    prompt = test_data[0]["prompt"]

    positions = compute_token_positions(prompt, tokenizer)

    assert positions["answer_start"] == prompt.rfind("Output:")
    assert positions["answer_onset"] == positions["answer_start"]


def test_parse_and_evaluate_json_and_yaml_predictions():
    _, test_data, _ = generate_structswitch_split(train_samples=3, test_samples=3, support_per_schema=5)
    sample = test_data[0]

    json_eval = evaluate_prediction(
        "```json\n" + sample["gold_answer"] + "\n```",
        expected_record=sample["expected_record"],
        expected_format="json",
    )
    yaml_eval = evaluate_prediction(
        sample["cf_answer"],
        expected_record=sample["expected_record"],
        expected_format="yaml",
    )

    assert json_eval["parseable"] is True
    assert json_eval["exact_match"] is True
    assert yaml_eval["parseable"] is True
    assert yaml_eval["exact_match"] is True


def test_yaml_rule_rejects_json_format_match_even_if_yaml_can_parse_it():
    parsed = parse_structured_output('{"name": "John Smith", "age": 34, "occupation": "teacher", "city": "Seattle"}')
    assert parsed["detected_format"] == "json"
