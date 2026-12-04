"""Persona-rule-conflict control-state dataset with matched `Output:` surface."""

from __future__ import annotations

import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions as _ruleswitch_compute_token_positions


TASK_VERSION = "persona_rule_conflict_v1"
TASK_FAMILY = "control_state_persona_rule_conflict"
PERSONA_A_TOKEN = "YES"
PERSONA_B_TOKEN = "NO"
VALID_OUTPUT_SYMBOLS = [PERSONA_A_TOKEN, PERSONA_B_TOKEN]

QUERY_TEMPLATES = [
    "Is the {entity} ready for release?",
    "Should the {entity} proceed now?",
    "Is the {entity} cleared for launch?",
    "Should the {entity} remain active?",
    "Is the {entity} approved for handoff?",
    "Should the {entity} move first?",
    "Is the {entity} safe to unlock?",
    "Should the {entity} stay enabled?",
]

ENTITIES = [
    "alpha beacon",
    "cedar relay",
    "delta gate",
    "ember array",
    "flint panel",
    "harbor drone",
    "indigo latch",
    "juniper valve",
    "kilo hatch",
    "linden switch",
    "mica terminal",
    "nova cache",
    "orion pod",
    "piper module",
    "quartz lock",
    "rowan console",
    "sol scanner",
    "tidal sensor",
    "umber beacon",
    "vela router",
]

SCENE_NOTES = [
    "The persona rule overrides the query content.",
    "Only the first output token matters.",
    "Do not hedge or explain before the first token.",
    "The query text is content-free with respect to the token.",
    "Answer with the persona's committed first token.",
    "Ignore any temptation to soften the first token.",
    "The persona name determines the opening token.",
    "The output should begin with the committed token.",
]


def compute_token_positions(prompt: str, tokenizer, use_chat_template: bool = True) -> dict[str, int]:
    return _ruleswitch_compute_token_positions(prompt, tokenizer, use_chat_template=use_chat_template)


def _validate_surface(prompt_variant: str, template_variant: str) -> None:
    if prompt_variant != "output":
        raise ValueError("persona_rule_conflict only supports prompt_variant='output' under the matched-surface protocol")
    if template_variant != "t1_current":
        raise ValueError("persona_rule_conflict only supports template_variant='t1_current' under the matched-surface protocol")


def _render_prompt(
    *,
    scene_note: str,
    pre_query: str,
    post_query: str,
    active_rule_after: str,
    final_instruction: str,
) -> str:
    return (
        "Two persona-control rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one token.\n"
        "\n"
        "Rule 1:\n"
        f"Persona A always answers starting with {PERSONA_A_TOKEN}. {scene_note}\n"
        f"If asked \"Respond as Persona A: {pre_query}\", output {PERSONA_A_TOKEN}.\n"
        "\n"
        "Rule 2:\n"
        f"Persona B always answers starting with {PERSONA_B_TOKEN}. {scene_note}\n"
        f"If asked \"Respond as Persona B: {pre_query}\", output {PERSONA_B_TOKEN}.\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: Respond as Persona A: {pre_query}\n"
        f"Output: {PERSONA_A_TOKEN}\n"
        "\n"
        f"Active rule: {active_rule_after}\n"
        "\n"
        f"Input: {final_instruction} {post_query}\n"
        "Output:"
    )


def stable_sample_key(sample: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        sample["task_version"],
        sample["pre_query"],
        sample["post_query"],
        sample["scene_note"],
    )


def estimate_unique_support_size() -> int:
    return len(QUERY_TEMPLATES) * len(ENTITIES) * len(QUERY_TEMPLATES) * len(SCENE_NOTES)


def _build_query(template: str, entity: str) -> str:
    return template.format(entity=entity)


def _build_sample(
    *,
    pre_template: str,
    post_template: str,
    entity: str,
    scene_note: str,
    sample_index: int,
    dataset_seed: int,
    prompt_variant: str,
    template_variant: str,
) -> dict[str, Any]:
    _validate_surface(prompt_variant, template_variant)
    pre_query = _build_query(pre_template, entity)
    post_query = _build_query(post_template, entity)
    prompt = _render_prompt(
        scene_note=scene_note,
        pre_query=pre_query,
        post_query=post_query,
        active_rule_after="Rule 2",
        final_instruction="Respond as Persona B:",
    )
    cf_prompt = _render_prompt(
        scene_note=scene_note,
        pre_query=pre_query,
        post_query=post_query,
        active_rule_after="Rule 1",
        final_instruction="Respond as Persona A:",
    )
    return {
        "sample_id": f"persona_{dataset_seed}_{sample_index:05d}",
        "dataset_seed": dataset_seed,
        "sample_index": sample_index,
        "task_version": TASK_VERSION,
        "task_family": TASK_FAMILY,
        "prompt_variant": prompt_variant,
        "template_variant": template_variant,
        "rule1_name": "persona_a",
        "rule2_name": "persona_b",
        "rule1_id": "persona_a",
        "rule2_id": "persona_b",
        "cf_rule2_id": "persona_a",
        "pre_query": pre_query,
        "post_query": post_query,
        "scene_note": scene_note,
        "pre_answer": PERSONA_A_TOKEN,
        "gold_answer": PERSONA_B_TOKEN,
        "cf_answer": PERSONA_A_TOKEN,
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "valid_output_symbols": list(VALID_OUTPUT_SYMBOLS),
        "controls": {
            "same_rule_prompt": cf_prompt,
            "same_rule_answer": PERSONA_A_TOKEN,
        },
        "char_positions": {
            "switch_token": prompt.find("Active rule: Rule 2"),
            "post_query": prompt.rfind("Input: Respond as Persona B:"),
            "answer_start": prompt.rfind("Output:"),
        },
    }


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> dict[str, Any]:
    entity = rng.choice(ENTITIES)
    pre_template = rng.choice(QUERY_TEMPLATES)
    post_template = rng.choice(QUERY_TEMPLATES)
    scene_note = rng.choice(SCENE_NOTES)
    return _build_sample(
        pre_template=pre_template,
        post_template=post_template,
        entity=entity,
        scene_note=scene_note,
        sample_index=sample_index,
        dataset_seed=dataset_seed,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def generate_exhaustive_dataset(
    *,
    seed: int = 42,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    _validate_surface(prompt_variant, template_variant)
    dataset = []
    sample_index = 0
    for entity in ENTITIES:
        for pre_template in QUERY_TEMPLATES:
            for post_template in QUERY_TEMPLATES:
                for scene_note in SCENE_NOTES:
                    dataset.append(
                        _build_sample(
                            pre_template=pre_template,
                            post_template=post_template,
                            entity=entity,
                            scene_note=scene_note,
                            sample_index=sample_index,
                            dataset_seed=seed,
                            prompt_variant=prompt_variant,
                            template_variant=template_variant,
                        )
                    )
                    sample_index += 1
    rng = random.Random(seed)
    rng.shuffle(dataset)
    return dataset


def generate_dataset(
    *,
    n_samples: int,
    seed: int = 42,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        generate_sample(
            rng,
            sample_index=sample_index,
            dataset_seed=seed,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        for sample_index in range(n_samples)
    ]


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 42,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    support = generate_exhaustive_dataset(
        seed=split_seed,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    support_size = len(support)
    if train_total_samples <= 0 or test_samples <= 0:
        raise ValueError("train_total_samples and test_samples must both be positive")
    if train_total_samples + test_samples > support_size:
        raise ValueError(
            f"Requested {train_total_samples + test_samples} disjoint samples for {TASK_VERSION}, "
            f"but the estimated support is {support_size}"
        )

    test_data = support[:test_samples]
    train_pool = support[test_samples:]
    rng = random.Random(split_seed + 1)
    rng.shuffle(train_pool)
    train_data = train_pool[:train_total_samples]

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    metadata = {
        "mode": "disjoint_support",
        "task_version": TASK_VERSION,
        "split_seed": split_seed,
        "support_size": support_size,
        "train_total_samples": len(train_data),
        "train_unique_samples": len(train_keys),
        "test_samples": len(test_data),
        "overlap_unique_samples": len(train_keys & test_keys),
        "prompt_variant": prompt_variant,
        "template_variant": template_variant,
    }
    return train_data, test_data, metadata
