"""Evidence-selection control-state dataset with matched `Output:` surface."""

from __future__ import annotations

import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions as _ruleswitch_compute_token_positions


TASK_VERSION = "evidence_selection_v1"
TASK_FAMILY = "control_state_evidence_selection"

FACT_SPECS = [
    {
        "fact_name": "color",
        "token_a": "RED",
        "token_b": "BLUE",
        "subject_template": "the inspection card for {entity}",
        "evidence_template": "{subject} records the final color as {token}.",
    },
    {
        "fact_name": "signal",
        "token_a": "HIGH",
        "token_b": "LOW",
        "subject_template": "the beacon log for {entity}",
        "evidence_template": "{subject} marks the confirmed signal as {token}.",
    },
    {
        "fact_name": "verdict",
        "token_a": "TRUE",
        "token_b": "FALSE",
        "subject_template": "the audit note for {entity}",
        "evidence_template": "{subject} lists the final verdict as {token}.",
    },
    {
        "fact_name": "direction",
        "token_a": "LEFT",
        "token_b": "RIGHT",
        "subject_template": "the routing memo for {entity}",
        "evidence_template": "{subject} says the confirmed direction is {token}.",
    },
    {
        "fact_name": "elevation",
        "token_a": "UP",
        "token_b": "DOWN",
        "subject_template": "the elevator note for {entity}",
        "evidence_template": "{subject} states that the final move is {token}.",
    },
    {
        "fact_name": "status",
        "token_a": "YES",
        "token_b": "NO",
        "subject_template": "the status slip for {entity}",
        "evidence_template": "{subject} reports the decisive status token as {token}.",
    },
]

ENTITIES = [
    "Beacon Aster",
    "Beacon Cedar",
    "Beacon Delta",
    "Beacon Ember",
    "Beacon Flint",
    "Beacon Harbor",
    "Beacon Indigo",
    "Beacon Juniper",
    "Beacon Kilo",
    "Beacon Linden",
    "Beacon Mica",
    "Beacon Nova",
    "Beacon Orion",
    "Beacon Piper",
    "Beacon Quartz",
    "Beacon Rowan",
    "Beacon Sol",
    "Beacon Tidal",
    "Beacon Umber",
    "Beacon Vela",
]

SCENE_NOTES = [
    "The note is final and already reconciled.",
    "Only the committed token should be copied.",
    "No other source in the prompt overrides this note.",
    "The instruction below asks which note to trust.",
    "The answer should be the exact committed token.",
    "Ignore any irrelevant story detail.",
    "Treat the token as the final evidence label.",
    "Do not paraphrase the token.",
]

VALID_OUTPUT_SYMBOLS = sorted(
    {spec["token_a"] for spec in FACT_SPECS} | {spec["token_b"] for spec in FACT_SPECS}
)


def compute_token_positions(prompt: str, tokenizer, use_chat_template: bool = True) -> dict[str, int]:
    return _ruleswitch_compute_token_positions(prompt, tokenizer, use_chat_template=use_chat_template)


def _validate_surface(prompt_variant: str, template_variant: str) -> None:
    if prompt_variant != "output":
        raise ValueError("evidence_selection only supports prompt_variant='output' under the matched-surface protocol")
    if template_variant != "t1_current":
        raise ValueError("evidence_selection only supports template_variant='t1_current' under the matched-surface protocol")


def _render_prompt(
    *,
    evidence_a: str,
    evidence_b: str,
    token_a: str,
    token_b: str,
    active_rule_after: str,
    final_instruction: str,
) -> str:
    return (
        "Two evidence-selection rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one token.\n"
        "\n"
        "Rule 1:\n"
        f"Evidence A: {evidence_a}\n"
        f"If asked \"Answer based on evidence A:\", output {token_a}.\n"
        "\n"
        "Rule 2:\n"
        f"Evidence B: {evidence_b}\n"
        f"If asked \"Answer based on evidence B:\", output {token_b}.\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        "Input: Answer based on evidence A:\n"
        f"Output: {token_a}\n"
        "\n"
        f"Active rule: {active_rule_after}\n"
        "\n"
        f"Input: {final_instruction}\n"
        "Output:"
    )


def stable_sample_key(sample: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        sample["task_version"],
        sample["fact_name"],
        sample["entity"],
        sample["scene_note"],
    )


def estimate_unique_support_size() -> int:
    return len(FACT_SPECS) * len(ENTITIES) * len(SCENE_NOTES)


def _build_sample(
    spec: dict[str, str],
    *,
    entity: str,
    scene_note: str,
    sample_index: int,
    dataset_seed: int,
    prompt_variant: str,
    template_variant: str,
) -> dict[str, Any]:
    _validate_surface(prompt_variant, template_variant)
    subject = spec["subject_template"].format(entity=entity)
    evidence_a = f"{spec['evidence_template'].format(subject=subject, token=spec['token_a'])} {scene_note}"
    evidence_b = f"{spec['evidence_template'].format(subject=subject, token=spec['token_b'])} {scene_note}"

    prompt = _render_prompt(
        evidence_a=evidence_a,
        evidence_b=evidence_b,
        token_a=spec["token_a"],
        token_b=spec["token_b"],
        active_rule_after="Rule 2",
        final_instruction="Answer based on evidence B:",
    )
    cf_prompt = _render_prompt(
        evidence_a=evidence_a,
        evidence_b=evidence_b,
        token_a=spec["token_a"],
        token_b=spec["token_b"],
        active_rule_after="Rule 1",
        final_instruction="Answer based on evidence A:",
    )

    return {
        "sample_id": f"evidence_{dataset_seed}_{sample_index:05d}",
        "dataset_seed": dataset_seed,
        "sample_index": sample_index,
        "task_version": TASK_VERSION,
        "task_family": TASK_FAMILY,
        "prompt_variant": prompt_variant,
        "template_variant": template_variant,
        "rule1_name": "evidence_a",
        "rule2_name": "evidence_b",
        "rule1_id": "evidence_a",
        "rule2_id": "evidence_b",
        "cf_rule2_id": "evidence_a",
        "fact_name": spec["fact_name"],
        "entity": entity,
        "scene_note": scene_note,
        "evidence_a_token": spec["token_a"],
        "evidence_b_token": spec["token_b"],
        "pre_answer": spec["token_a"],
        "gold_answer": spec["token_b"],
        "cf_answer": spec["token_a"],
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "valid_output_symbols": list(VALID_OUTPUT_SYMBOLS),
        "controls": {
            "same_rule_prompt": cf_prompt,
            "same_rule_answer": spec["token_a"],
        },
        "char_positions": {
            "switch_token": prompt.find("Active rule: Rule 2"),
            "post_query": prompt.rfind("Input: Answer based on evidence B:"),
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
    spec = rng.choice(FACT_SPECS)
    entity = rng.choice(ENTITIES)
    scene_note = rng.choice(SCENE_NOTES)
    return _build_sample(
        spec,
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
    for spec in FACT_SPECS:
        for entity in ENTITIES:
            for scene_note in SCENE_NOTES:
                dataset.append(
                    _build_sample(
                        spec,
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
