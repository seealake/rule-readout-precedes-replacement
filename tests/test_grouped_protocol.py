import copy
import itertools
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from src.datasets.ruleswitch.grouped_protocol import (
    build_canonical_inventory,
    build_grouped_split,
    materialize_pairs,
)


@pytest.fixture(scope="module")
def inventory():
    return build_canonical_inventory()


def test_generator_import_only_enumerates_default_size():
    script = """
import itertools
seen = []
original = itertools.permutations
def record(items, *args):
    seen.append(len(items))
    return original(items, *args)
itertools.permutations = record
from src.datasets.ruleswitch.generator import ALL_RULES, _get_task_rules
assert len(ALL_RULES) == 6
assert seen and set(seen) == {3}, seen
assert _get_task_rules('v2.2') is ALL_RULES
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )


def test_inventory_covers_rules_and_queries_with_exact_donors(inventory):
    assert len(inventory) == 270
    assert len({row["prompt"] for row in inventory}) == 270
    assert len({tuple(row["group_key"]) for row in inventory}) == 54
    assert set(Counter(row["rule2_id"] for row in inventory).values()) == {45}
    assert len({(row["rule1_id"], row["rule2_id"], row["pre_query_input"], row["post_query_input"])
                for row in inventory}) == 270
    for row in inventory:
        assert len(row["cf_indices"]) == 4
        assert inventory[row["cf_index"]]["prompt"] == row["cf_prompt"]
        for cf_index in row["cf_indices"]:
            donor = inventory[cf_index]
            assert donor["group_key"] == row["group_key"]
            assert donor["rule2"] not in (row["rule1"], row["rule2"])


@pytest.mark.parametrize("seed", [42, 123, 777])
def test_grouped_split_has_balanced_disjoint_inputs_and_donors(inventory, seed):
    split = build_grouped_split(inventory, split_seed=seed, cf_seed=seed + 1000)
    prompts = {}
    group_sets = {}
    for name, n, pair_count, per_label in [("train", 150, 600, 25), ("val", 30, 120, 5), ("test", 90, 90, 15)]:
        indices = split[f"{name}_indices"]
        pairs = split[f"{name}_pairs"]
        assert len(indices) == len(set(indices)) == n
        assert len(pairs) == pair_count
        assert set(split["label_counts"][name].values()) == {per_label}
        assert len(split["label_counts"][name]) == 6
        assert all(pair["base_index"] in indices and pair["cf_index"] in indices for pair in pairs)
        prompts[name] = {inventory[i]["prompt"] for i in indices}
        group_sets[name] = {tuple(inventory[i]["group_key"]) for i in indices}
    for left, right in itertools.combinations(prompts, 2):
        assert prompts[left].isdisjoint(prompts[right])
        assert group_sets[left].isdisjoint(group_sets[right])
    assert set().union(*prompts.values()) == {row["prompt"] for row in inventory}
    assert len({pair["base_index"] for pair in split["test_pairs"]}) == 90


def test_split_and_counterfactual_randomness_are_separate(inventory):
    first = build_grouped_split(inventory, split_seed=42, cf_seed=1042)
    assert first == build_grouped_split(inventory, split_seed=42, cf_seed=1042)
    changed_donors = build_grouped_split(inventory, split_seed=42, cf_seed=1043)
    for name in ("train", "val", "test"):
        assert first[f"{name}_indices"] == changed_donors[f"{name}_indices"]
    assert first["train_pairs"] == changed_donors["train_pairs"]
    assert first["val_pairs"] == changed_donors["val_pairs"]
    assert first["test_pairs"] != changed_donors["test_pairs"]
    changed_groups = build_grouped_split(inventory, split_seed=123, cf_seed=1042)
    assert first["test_indices"] != changed_groups["test_indices"]


def test_materialized_pairs_match_donor_and_preserve_inventory(inventory):
    snapshot = copy.deepcopy(inventory)
    split = build_grouped_split(inventory, split_seed=42, cf_seed=1042)
    samples = materialize_pairs(inventory, split["test_pairs"])
    assert inventory == snapshot
    assert len({sample["pair_id"] for sample in samples}) == len(samples)
    for index, (pair, sample) in enumerate(zip(split["test_pairs"], samples)):
        base, donor = inventory[pair["base_index"]], inventory[pair["cf_index"]]
        assert sample["sample_index"] == index
        assert sample["prompt"] == base["prompt"]
        assert sample["gold_answer"] == base["gold_answer"]
        assert sample["cf_prompt"] == donor["prompt"]
        assert sample["cf_answer"] == donor["gold_answer"]
        assert sample["cf_rule2_id"] == donor["rule2_id"]
        assert sample["cf_rule2"] == donor["rule2"]
    # Answer collisions are retained rather than selecting only changed-answer pairs.
    assert any(sample["gold_answer"] == sample["cf_answer"] for sample in samples)
    assert any(sample["gold_answer"] != sample["cf_answer"] for sample in samples)
    samples[0]["rule1"]["A"] = "changed"
    assert inventory == snapshot


def test_split_rejects_missing_group_members(inventory):
    with pytest.raises(ValueError, match="five distinct second rules"):
        build_grouped_split(inventory[:-1], split_seed=42, cf_seed=1042)


def test_materialization_rejects_a_different_query(inventory):
    base = inventory[0]
    invalid = next(i for i, row in enumerate(inventory) if row["group_key"] != base["group_key"])
    with pytest.raises(ValueError, match="change only the second rule"):
        materialize_pairs(inventory, [{"base_index": 0, "cf_index": invalid}])
