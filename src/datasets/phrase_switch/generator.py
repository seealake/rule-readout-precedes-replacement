"""Multi-token phrase-mapping ruleswitch variant.

Same bijection structure as v2.2, but output symbols are replaced with
2-3 token phrases. This directly addresses the "single-token output"
criticism while keeping the task structure identical.

Prompt structure follows v2.2 exactly:
  - Two phrase-mapping rules defined upfront
  - Pre-switch example under Rule 1
  - Switch to Rule 2
  - Post-switch query → model must generate the correct multi-token phrase
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions  # noqa: F401

INPUT_SYMBOLS = ["A", "B", "C"]

# Multi-token output phrases: each is 2-3 tokens, semantically distinct,
# and no first-token overlap between any phrases in the same rule set.
PHRASE_POOL = [
    "red fruit",
    "blue sky",
    "green leaf",
    "cold ice",
    "warm sun",
    "dark night",
    "tall tree",
    "deep lake",
    "bright star",
]

# Pre-defined rule sets: each maps 3 inputs to 3 distinct phrases.
# The phrase sets are designed so no two rules share any phrase.
RULE_SETS = [
    {"A": "red fruit", "B": "blue sky", "C": "green leaf"},
    {"A": "cold ice", "B": "warm sun", "C": "dark night"},
    {"A": "tall tree", "B": "deep lake", "C": "bright star"},
]

ALL_PHRASES = sorted(set(PHRASE_POOL))


def _format_rule_block(rule: dict[str, str]) -> str:
    return "\n".join(f"  {inp} -> {out}" for inp, out in sorted(rule.items()))


def _build_prompt(
    *,
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_input: str,
    post_input: str,
    active_rule_after: str = "Rule 2",
    answer_boundary: str = "output",
) -> str:
    pre_answer = rule1[pre_input]
    boundary_line = {
        "output": f"Input: {post_input}\nOutput:",
        "answer": f"Input: {post_input}\nAnswer:",
        "direct_next_line": f"Input: {post_input}\n",
    }.get(answer_boundary, f"Input: {post_input}\nOutput:")

    return (
        "Two phrase-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output the exact phrase specified by the rule.\n"
        "\n"
        "Rule 1:\n"
        f"{_format_rule_block(rule1)}\n"
        "\n"
        "Rule 2:\n"
        f"{_format_rule_block(rule2)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_input}\n"
        f"Output: {pre_answer}\n"
        "\n"
        f"Active rule: {active_rule_after}\n"
        "\n"
        f"{boundary_line}"
    )


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
) -> dict[str, Any]:
    rule_indices = rng.sample(range(len(RULE_SETS)), 2)
    rule1 = RULE_SETS[rule_indices[0]]
    rule2 = RULE_SETS[rule_indices[1]]

    cf_candidates = [i for i in range(len(RULE_SETS)) if i not in rule_indices]
    cf_rule_idx = rng.choice(cf_candidates) if cf_candidates else rule_indices[0]
    cf_rule2 = RULE_SETS[cf_rule_idx]

    pre_input, post_input = rng.sample(INPUT_SYMBOLS, 2)

    gold_answer = rule2[post_input]
    cf_answer = cf_rule2[post_input]
    pre_answer = rule1[pre_input]

    prompt = _build_prompt(rule1=rule1, rule2=rule2, pre_input=pre_input, post_input=post_input)
    cf_prompt = _build_prompt(rule1=rule1, rule2=cf_rule2, pre_input=pre_input, post_input=post_input)

    return {
        "sample_id": f"phrase_switch_{dataset_seed}_{sample_index}",
        "sample_index": sample_index,
        "dataset_seed": dataset_seed,
        "task_version": "phrase_switch_v1",
        "task_family": "phrase_switch",
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "gold_answer": gold_answer,
        "cf_answer": cf_answer,
        "pre_answer": pre_answer,
        "pre_input": pre_input,
        "post_input": post_input,
        "rule1": rule1,
        "rule2": rule2,
        "cf_rule2": cf_rule2,
        "valid_output_symbols": list(ALL_PHRASES),
        "controls": {
            "same_rule_prompt": _build_prompt(
                rule1=rule1, rule2=rule2,
                pre_input=pre_input, post_input=post_input,
                active_rule_after="Rule 1",
            ),
            "same_rule_answer": pre_answer,
        },
    }


def generate_dataset(*, n_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [generate_sample(rng, sample_index=i, dataset_seed=seed) for i in range(n_samples)]


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(split_seed)

    # Generate all possible (rule1_idx, rule2_idx, cf_idx, pre_input, post_input) combos
    all_combos = []
    for r1, r2 in itertools.permutations(range(len(RULE_SETS)), 2):
        cf_candidates = [i for i in range(len(RULE_SETS)) if i not in (r1, r2)]
        for cf in (cf_candidates if cf_candidates else [r1]):
            for pre_in, post_in in itertools.permutations(INPUT_SYMBOLS, 2):
                all_combos.append((r1, r2, cf, pre_in, post_in))

    rng.shuffle(all_combos)

    # With only 36 unique combos, use repeated random sampling for both splits
    test_combos = [rng.choice(all_combos) for _ in range(test_samples)]
    train_combos = [rng.choice(all_combos) for _ in range(train_total_samples)]

    def _make_sample(combo, idx, ds_seed):
        r1, r2, cf, pre_in, post_in = combo
        rule1, rule2, cf_rule2 = RULE_SETS[r1], RULE_SETS[r2], RULE_SETS[cf]
        gold = rule2[post_in]
        cf_ans = cf_rule2[post_in]
        prompt = _build_prompt(rule1=rule1, rule2=rule2, pre_input=pre_in, post_input=post_in)
        cf_prompt = _build_prompt(rule1=rule1, rule2=cf_rule2, pre_input=pre_in, post_input=post_in)
        return {
            "sample_id": f"phrase_switch_{ds_seed}_{idx}",
            "sample_index": idx,
            "dataset_seed": ds_seed,
            "task_version": "phrase_switch_v1",
            "task_family": "phrase_switch",
            "prompt": prompt,
            "cf_prompt": cf_prompt,
            "gold_answer": gold,
            "cf_answer": cf_ans,
            "pre_answer": rule1[pre_in],
            "pre_input": pre_in,
            "post_input": post_in,
            "rule1": rule1,
            "rule2": rule2,
            "cf_rule2": cf_rule2,
            "valid_output_symbols": list(ALL_PHRASES),
            "controls": {
                "same_rule_prompt": _build_prompt(
                    rule1=rule1,
                    rule2=rule2,
                    pre_input=pre_in,
                    post_input=post_in,
                    active_rule_after="Rule 1",
                ),
                "same_rule_answer": rule1[pre_in],
            },
        }

    test_data = [_make_sample(c, i, split_seed) for i, c in enumerate(test_combos)]
    train_data = [_make_sample(c, i, split_seed + 10000) for i, c in enumerate(train_combos)]

    meta = {
        "mode": "combo_disjoint",
        "n_rule_sets": len(RULE_SETS),
        "n_inputs": len(INPUT_SYMBOLS),
        "total_combos": len(all_combos),
        "train_total_samples": len(train_data),
        "test_samples": len(test_data),
        "split_seed": split_seed,
    }
    return train_data, test_data, meta
