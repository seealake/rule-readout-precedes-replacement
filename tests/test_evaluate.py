"""Tests for evaluation utilities v2."""

from src.datasets.ruleswitch.evaluate import evaluate_batch, exact_match, parse_answer


def test_parse_answer_prefers_standalone_valid_symbol_tokens():
    valid_symbols = {"V", "W", "X", "Y", "Z"}
    assert parse_answer("Your answer is Z.", valid_symbols=valid_symbols) == "Z"


def test_parse_answer_handles_prefixed_output_marker():
    valid_symbols = {"W", "X", "Y", "Z"}
    assert parse_answer("Output: W", valid_symbols=valid_symbols) == "W"
    assert exact_match("Output: W", "W", valid_symbols=valid_symbols)


def test_parse_answer_single_symbol():
    assert parse_answer("X") == "X"
    assert parse_answer(" X") == "X"
    assert parse_answer("X\n") == "X"
    assert parse_answer(" X ") == "X"


def test_parse_answer_with_extra_text():
    assert parse_answer("X is the answer") == "X"
    assert parse_answer("The answer is X") == "X"


def test_parse_answer_empty():
    assert parse_answer("") == ""
    assert parse_answer("   ") == ""
    assert parse_answer("abc") == ""  # no valid symbol


def test_exact_match():
    assert exact_match("X", "X") is True
    assert exact_match("Y", "X") is False
    assert exact_match(" X", "X") is True
    assert exact_match("", "X") is False


def test_evaluate_batch():
    predictions = ["X", "Y", "Z", "X"]
    targets = ["X", "Y", "X", "Z"]
    result = evaluate_batch(predictions, targets)
    assert result["exact_match"] == 0.5  # 2 out of 4
    assert result["n_samples"] == 4


def test_evaluate_batch_with_noise():
    predictions = [" X\n", "The answer is Y", "Z!", "hmm"]
    targets = ["X", "Y", "Z", "X"]
    result = evaluate_batch(predictions, targets)
    assert result["exact_match"] == 0.75  # first 3 correct, last wrong
