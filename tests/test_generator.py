"""Tests for rule-switching data generator (v2.2 default)."""

from src.datasets.ruleswitch.generator import (
    ALL_RULES,
    INPUT_SYMBOLS,
    OOD_SYMBOL_OUTPUTS,
    OUTPUT_SYMBOLS,
    DIRECT_NEXT_LINE_MARKER,
    WORD_INPUTS,
    compute_token_positions,
    generate_disjoint_random_train_test,
    format_prompt_v22,
    format_prompt_v22_no_switch,
    generate_disjoint_train_test_from_exhaustive,
    generate_dataset,
    generate_exhaustive_dataset,
    generate_ood_dataset,
    generate_sample,
    rule_id,
    stable_sample_key,
)

import random


class DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert not tokenize
        return messages[0]["content"]

    def __call__(self, text, return_offsets_mapping=False):
        encoding = {
            "input_ids": list(range(len(text))),
        }
        if return_offsets_mapping:
            encoding["offset_mapping"] = [(idx, idx + 1) for idx in range(len(text))]
        return encoding


def test_all_rules_are_bijections():
    for rule in ALL_RULES:
        assert set(rule.keys()) == set(INPUT_SYMBOLS)
        assert set(rule.values()) == set(OUTPUT_SYMBOLS)
    assert len(ALL_RULES) == 6


def test_v22_prompt_has_both_rules_upfront():
    """v2.2: both Rule 1 and Rule 2 are defined at the top of the prompt."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2")
    prompt = sample["prompt"]

    # Both rules appear before any query
    rule1_pos = prompt.find("Rule 1:")
    rule2_pos = prompt.find("Rule 2:")
    first_input_pos = prompt.find("Input:")

    assert rule1_pos >= 0
    assert rule2_pos >= 0
    assert rule1_pos < rule2_pos < first_input_pos


def test_v22_switch_is_by_id_only():
    """v2.2: switch point only says 'Active rule: Rule 2', no rule content re-displayed."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2")
    prompt = sample["prompt"]

    # "Active rule: Rule 2" appears (the switch)
    assert "Active rule: Rule 2" in prompt

    # The rule content should only appear once (in the definitions section)
    # NOT re-displayed at the switch point
    r2_block = "\n".join(f"{k} -> {v}" for k, v in sample["rule2"].items())
    assert prompt.count(r2_block) == 1, "Rule 2 content should appear exactly once (in definitions)"


def test_v22_no_switch_control_keeps_rule1():
    """Same-rule control: both rules defined, but active stays Rule 1."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2")
    ctrl = sample["controls"]["same_rule_prompt"]

    # Should have "Active rule: Rule 1" twice, never "Active rule: Rule 2"
    assert ctrl.count("Active rule: Rule 1") == 2
    assert "Active rule: Rule 2" not in ctrl


def test_v22_no_switch_control_still_shows_both_rules():
    """Same-rule control should still define both rules (same structure, different active)."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2")
    ctrl = sample["controls"]["same_rule_prompt"]
    assert "Rule 1:" in ctrl
    assert "Rule 2:" in ctrl


def test_v22_cf_only_changes_rule2_content():
    """Counterfactual changes Rule 2's content but not the structure."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2")

    # Both prompts have "Active rule: Rule 2" at the switch
    assert "Active rule: Rule 2" in sample["prompt"]
    assert "Active rule: Rule 2" in sample["cf_prompt"]

    # Rule 2 content differs between base and cf
    assert sample["rule2"] != sample["cf_rule2"]

    # Rule 1 is the same in both
    r1_block = "\n".join(f"{k} -> {v}" for k, v in sample["rule1"].items())
    assert r1_block in sample["prompt"]
    assert r1_block in sample["cf_prompt"]


def test_generate_sample_core_fields():
    rng = random.Random(42)
    sample = generate_sample(rng)

    assert sample["rule1"] != sample["rule2"]
    assert sample["gold_answer"] == sample["rule2"][sample["post_query_input"]]
    assert sample["gold_answer"] in OUTPUT_SYMBOLS
    assert sample["pre_answer"] == sample["rule1"][sample["pre_query_input"]]
    assert sample["task_version"] == "v2.2"
    assert sample["controls"]["same_rule_answer"] == sample["rule1"][sample["post_query_input"]]

    # Char positions ordered
    pos = sample["char_positions"]
    assert pos["pre_query"] < pos["switch_token"]
    assert pos["switch_token"] < pos["post_query"]
    assert pos["post_query"] < pos["answer_start"]


def test_generate_dataset_size():
    assert len(generate_dataset(n_samples=20, seed=42)) == 20


def test_generate_dataset_reproducible():
    d1 = generate_dataset(n_samples=10, seed=123)
    d2 = generate_dataset(n_samples=10, seed=123)
    assert d1[0]["prompt"] == d2[0]["prompt"]
    assert d1[0]["gold_answer"] == d2[0]["gold_answer"]


def test_gold_answer_always_valid_symbol():
    for s in generate_dataset(n_samples=100, seed=42):
        assert s["gold_answer"] in OUTPUT_SYMBOLS
        assert s["cf_answer"] in OUTPUT_SYMBOLS
        assert s["pre_answer"] in OUTPUT_SYMBOLS
        assert s["controls"]["same_rule_answer"] in OUTPUT_SYMBOLS


def test_exhaustive_dataset_covers_all_combinations():
    dataset = generate_exhaustive_dataset(seed=42)
    assert len(dataset) == 270
    assert len({(s["rule1_id"], s["rule2_id"]) for s in dataset}) == 30
    assert len({(s["pre_query_input"], s["post_query_input"]) for s in dataset}) == 9


def test_disjoint_exhaustive_split_has_no_unique_overlap():
    train_data, test_data, meta = generate_disjoint_train_test_from_exhaustive(
        train_total_samples=1000,
        test_samples=90,
        split_seed=123,
    )

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}

    assert len(test_data) == 90
    assert len(train_data) == 1000
    assert train_keys.isdisjoint(test_keys)
    assert meta["overlap_unique_samples"] == 0
    assert meta["train_unique_samples"] == 180


def test_v22_4x4_generate_sample_core_fields():
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2_4x4")

    assert sample["task_version"] == "v2.2_4x4"
    assert sample["task_family"] == "symbol_map_switch"
    assert sample["symbolic_arity"] == 4
    assert len(sample["rule1"]) == 4
    assert len(sample["rule2"]) == 4
    assert len(set(sample["rule1"].keys())) == 4
    assert len(set(sample["rule1"].values())) == 4
    assert len(sample["valid_output_symbols"]) == 4
    assert sample["gold_answer"] in sample["valid_output_symbols"]


def test_v22_2x2_generate_sample_core_fields():
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2_2x2")

    assert sample["task_version"] == "v2.2_2x2"
    assert sample["task_family"] == "symbol_map_switch"
    assert sample["symbolic_arity"] == 2
    assert len(sample["rule1"]) == 2
    assert len(sample["rule2"]) == 2
    assert len(set(sample["rule1"].keys())) == 2
    assert len(set(sample["rule1"].values())) == 2
    assert len(sample["valid_output_symbols"]) == 2
    assert sample["gold_answer"] in sample["valid_output_symbols"]
    assert sample["cf_rule2"] == sample["rule1"]
    assert sample["cf_answer"] == sample["controls"]["same_rule_answer"]


def test_v22_5x5_generate_sample_core_fields():
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.2_5x5")

    assert sample["task_version"] == "v2.2_5x5"
    assert sample["task_family"] == "symbol_map_switch"
    assert sample["symbolic_arity"] == 5
    assert len(sample["rule1"]) == 5
    assert len(sample["rule2"]) == 5
    assert len(set(sample["rule1"].keys())) == 5
    assert len(set(sample["rule1"].values())) == 5
    assert len(sample["valid_output_symbols"]) == 5
    assert sample["gold_answer"] in sample["valid_output_symbols"]


def test_extended_symbolic_arities_generate_sample_core_fields():
    cases = [
        ("v2.2_6x6", 6),
        ("v2.2_7x7", 7),
        ("v2.2_8x8", 8),
    ]

    for task_version, expected_arity in cases:
        sample = generate_sample(random.Random(42), task_version=task_version)
        assert sample["task_version"] == task_version
        assert sample["task_family"] == "symbol_map_switch"
        assert sample["symbolic_arity"] == expected_arity
        assert len(sample["rule1"]) == expected_arity
        assert len(sample["rule2"]) == expected_arity
        assert len(set(sample["rule1"].keys())) == expected_arity
        assert len(set(sample["rule1"].values())) == expected_arity
        assert len(sample["valid_output_symbols"]) == expected_arity
        assert sample["gold_answer"] in sample["valid_output_symbols"]


def test_disjoint_random_split_supports_large_symbolic_task():
    train_data, test_data, meta = generate_disjoint_random_train_test(
        train_total_samples=128,
        test_samples=64,
        split_seed=123,
        task_version="v2.2_5x5",
    )

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}

    assert len(train_data) == 128
    assert len(test_data) == 64
    assert train_keys.isdisjoint(test_keys)
    assert meta["mode"] == "disjoint_random_support"
    assert meta["overlap_unique_samples"] == 0


def test_v22_2x2_exhaustive_dataset_covers_small_support():
    dataset = generate_exhaustive_dataset(seed=42, task_version="v2.2_2x2")
    assert len(dataset) == 8
    assert len({(sample["rule1_id"], sample["rule2_id"]) for sample in dataset}) == 2
    assert len({(sample["pre_query_input"], sample["post_query_input"]) for sample in dataset}) == 4
    assert all(sample["cf_rule2"] == sample["rule1"] for sample in dataset)


def test_v21_backward_compat():
    """v2.1 still works via task_version parameter."""
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.1")
    assert sample["task_version"] == "v2.1"
    assert "Switch rule now." in sample["prompt"]
    assert "Rule 1:" not in sample["prompt"]  # v2.1 doesn't use "Rule 1:" label


def test_v23_prompt_has_category_rules_upfront():
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.3")
    prompt = sample["prompt"]

    assert sample["task_family"] == "semantic_category_switch"
    assert "animal words" in prompt
    assert "tool words" in prompt
    assert "fruit words" in prompt
    assert prompt.find("Rule 2:") < prompt.find(f"Input: {sample['display_pre_query_input']}")


def test_v23_generate_sample_core_fields():
    rng = random.Random(42)
    sample = generate_sample(rng, task_version="v2.3")

    assert sample["pre_query_input"] in WORD_INPUTS
    assert sample["post_query_input"] in WORD_INPUTS
    assert sample["gold_answer"] == sample["rule2"][sample["post_query_input"]]
    assert sample["pre_answer"] == sample["rule1"][sample["pre_query_input"]]
    assert sample["controls"]["same_rule_answer"] == sample["rule1"][sample["post_query_input"]]
    assert sample["pre_query_category"] in {"animal", "tool", "fruit"}
    assert sample["post_query_category"] in {"animal", "tool", "fruit"}
    assert f"Input: {sample['display_post_query_input']}" in sample["prompt"]


def test_v23_exhaustive_dataset_covers_all_word_queries():
    dataset = generate_exhaustive_dataset(seed=42, task_version="v2.3")
    assert len(dataset) == 2430
    assert len({(s["rule1_id"], s["rule2_id"]) for s in dataset}) == 30
    assert len({(s["pre_query_input"], s["post_query_input"]) for s in dataset}) == len(WORD_INPUTS) ** 2


def test_v23_symbol_ood_remaps_word_inputs_and_output_symbols():
    sample = generate_ood_dataset(variant="symbol", n_samples=1, seed=42, task_version="v2.3")[0]
    assert sample["display_post_query_input"] != sample["post_query_input"]
    assert sample["gold_answer"] in OOD_SYMBOL_OUTPUTS
    assert sample["cf_answer"] in OOD_SYMBOL_OUTPUTS
    assert set(sample["valid_output_symbols"]) == set(OOD_SYMBOL_OUTPUTS)
    assert f"Input: {sample['display_post_query_input']}" in sample["prompt"]


def test_generate_paraphrase_ood_keeps_landmarks():
    sample = generate_ood_dataset(variant="paraphrase", n_samples=1, seed=42)[0]
    assert sample["ood_variant"] == "paraphrase"
    assert "Active rule: Rule 2" in sample["prompt"]
    assert sample["prompt"].count("Input:") == 2
    assert sample["prompt"].count("Output:") == 2


def test_generate_symbol_ood_remaps_output_symbols():
    sample = generate_ood_dataset(variant="symbol", n_samples=1, seed=42)[0]
    assert sample["ood_variant"] == "symbol"
    assert sample["gold_answer"] in OOD_SYMBOL_OUTPUTS
    assert sample["cf_answer"] in OOD_SYMBOL_OUTPUTS
    assert set(sample["valid_output_symbols"]) == set(OOD_SYMBOL_OUTPUTS)


def test_generate_prompt_format_ood_keeps_switch_and_answer_markers():
    sample = generate_ood_dataset(variant="prompt_format", n_samples=1, seed=42)[0]
    assert sample["ood_variant"] == "prompt_format"
    assert "[Definitions]" in sample["prompt"]
    assert "[Evaluation]" in sample["prompt"]
    assert "Active rule: Rule 2" in sample["prompt"]
    assert sample["prompt"].rstrip().endswith("Output:")


def test_prompt_variants_change_final_answer_boundary_only():
    rule1 = ALL_RULES[0]
    rule2 = ALL_RULES[1]

    answer_prompt = format_prompt_v22(rule1, rule2, "A", "B", prompt_variant="answer")
    direct_prompt = format_prompt_v22(rule1, rule2, "A", "B", prompt_variant="direct_next_line")
    blank_prompt = format_prompt_v22_no_switch(rule1, rule2, "A", "B", prompt_variant="blank_line")

    assert answer_prompt.rstrip().endswith("Answer:")
    assert DIRECT_NEXT_LINE_MARKER in direct_prompt
    assert direct_prompt.rstrip().endswith(DIRECT_NEXT_LINE_MARKER)
    assert blank_prompt.endswith("Input: B\n\n")


def test_compute_token_positions_uses_last_answer_boundary_marker():
    tokenizer = DummyTokenizer()
    prompt = format_prompt_v22(ALL_RULES[0], ALL_RULES[1], "A", "B", prompt_variant="answer")

    positions = compute_token_positions(prompt, tokenizer)

    assert positions["post_query_input"] == prompt.rfind("Input:")
    assert positions["answer_start"] == prompt.rfind("Answer:")
    assert positions["pre_answer"] == positions["answer_start"]


def test_compute_token_positions_falls_back_for_blank_line_variant():
    tokenizer = DummyTokenizer()
    prompt = format_prompt_v22(ALL_RULES[0], ALL_RULES[1], "A", "C", prompt_variant="blank_line")

    positions = compute_token_positions(prompt, tokenizer)

    assert positions["answer_start"] == positions["generation_boundary"]
    assert positions["generation_boundary"] == len(prompt.rstrip()) - 1
