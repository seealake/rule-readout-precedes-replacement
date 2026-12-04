from __future__ import annotations

import copy
import hashlib
import random
from collections import Counter, defaultdict
from typing import Any

from src.datasets.ruleswitch.generator import generate_exhaustive_dataset


def build_canonical_inventory() -> list[dict[str, Any]]:
    inventory = generate_exhaustive_dataset(task_version="v2.2")
    prompt_indices = {sample["prompt"]: index for index, sample in enumerate(inventory)}
    if len(prompt_indices) != len(inventory):
        raise ValueError("The canonical inventory contains duplicate prompts")

    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(inventory):
        group = (sample["rule1_id"], sample["pre_query_input"], sample["post_query_input"])
        sample["prompt_index"] = index
        sample["group_key"] = list(group)
        groups[group].append(index)

    for index, sample in enumerate(inventory):
        sample["cf_indices"] = [other for other in groups[tuple(sample["group_key"])] if other != index]
        sample["cf_index"] = prompt_indices[sample["cf_prompt"]]
        if sample["cf_index"] not in sample["cf_indices"]:
            raise ValueError("Counterfactual prompt leaves its rule/query group")
    return inventory


def build_grouped_split(
    inventory: list[dict[str, Any]],
    *,
    split_seed: int,
    cf_seed: int,
) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(inventory):
        if sample["prompt_index"] != index:
            raise ValueError("Inventory prompt indices must match their row positions")
        groups[tuple(sample["group_key"])].append(index)

    by_rule1: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for group, indices in groups.items():
        if len(indices) != 5 or len({inventory[i]["rule2_id"] for i in indices}) != 5:
            raise ValueError("Canonical groups must contain five distinct second rules")
        by_rule1[group[0]].append(group)
    if len(by_rule1) != 6 or any(len(rule_groups) != 9 for rule_groups in by_rule1.values()):
        raise ValueError("Expected six first rules with nine query groups each")

    rng = random.Random(split_seed)
    partition_groups: dict[str, list[tuple[str, str, str]]] = {"train": [], "val": [], "test": []}
    for rule1 in sorted(by_rule1):
        rule_groups = sorted(by_rule1[rule1])
        rng.shuffle(rule_groups)
        partition_groups["train"].extend(rule_groups[:5])
        partition_groups["val"].extend(rule_groups[5:6])
        partition_groups["test"].extend(rule_groups[6:])

    result: dict[str, Any] = {
        "mode": "rule1_query_group_disjoint",
        "task_version": "v2.2",
        "split_seed": split_seed,
        "cf_seed": cf_seed,
        "group_fields": ["rule1_id", "pre_query_input", "post_query_input"],
        "group_counts": {},
        "label_counts": {},
    }
    cf_rng = random.Random(cf_seed)
    for partition, selected_groups in partition_groups.items():
        indices = sorted(index for group in selected_groups for index in groups[group])
        members = set(indices)
        pairs = []
        for base_index in indices:
            candidates = inventory[base_index]["cf_indices"]
            expected = set(groups[tuple(inventory[base_index]["group_key"])]) - {base_index}
            if len(candidates) != 4 or set(candidates) != expected or not set(candidates) <= members:
                raise ValueError("Counterfactual candidates must be the other four prompts in the group")
            # Fit all within-group transports; keep exactly one donor per test prompt.
            donors = [cf_rng.choice(candidates)] if partition == "test" else candidates
            pairs.extend({"base_index": base_index, "cf_index": donor} for donor in donors)
        result[f"{partition}_indices"] = indices
        result[f"{partition}_pairs"] = pairs
        result["group_counts"][partition] = len(selected_groups)
        result["label_counts"][partition] = dict(sorted(Counter(inventory[i]["rule2_id"] for i in indices).items()))
    return result


def materialize_pairs(
    inventory: list[dict[str, Any]],
    pairs: list[dict[str, int]],
) -> list[dict[str, Any]]:
    samples = []
    for sample_index, pair in enumerate(pairs):
        base_index, cf_index = pair["base_index"], pair["cf_index"]
        base, donor = inventory[base_index], inventory[cf_index]
        if cf_index not in base["cf_indices"]:
            raise ValueError("Counterfactual must change only the second rule within a query group")
        sample = copy.deepcopy(base)
        sample.update(
            base_index=base_index,
            cf_index=cf_index,
            sample_index=sample_index,
            cf_rule2=copy.deepcopy(donor["rule2"]),
            cf_rule2_id=donor["rule2_id"],
            cf_answer=donor["gold_answer"],
            cf_prompt=donor["prompt"],
            pair_id=hashlib.sha256(f"{base['prompt']}\0{donor['prompt']}".encode()).hexdigest()[:16],
        )
        samples.append(sample)
    return samples
