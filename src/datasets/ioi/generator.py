"""Naturalistic indirect-object-identification prompt generator."""

from __future__ import annotations

import random
from typing import Any


TASK_VERSION = "ioi_v1"

NAMES = [
    "Alice",
    "Bob",
    "Carol",
    "David",
    "Emma",
    "Frank",
    "Grace",
    "Henry",
    "Ivy",
    "Jack",
    "Liam",
    "Maya",
]

OBJECTS = [
    "book",
    "package",
    "notebook",
    "painting",
    "ticket",
    "scarf",
    "camera",
    "journal",
    "letter",
    "bottle",
    "laptop",
    "map",
]

PLACES = [
    "the library",
    "the station",
    "the museum",
    "the market",
    "the office",
    "the garden",
    "the workshop",
    "the theater",
    "the harbor",
    "the campus",
]

ACTIVITIES = [
    "finished shopping",
    "wrapped up a meeting",
    "left the cafe",
    "returned from lunch",
    "checked the schedule",
    "talked about the plan",
    "reviewed the notes",
    "waited for the train",
]

TEMPLATES = [
    {
        "template_id": "met_before_transfer",
        "prompt": (
            "After {sender}, {recipient}, and {distractor} {activity} at {place}, "
            "{sender} gave the {object_name} to {recipient}. "
            "Who received the {object_name}?\n"
            "Answer:"
        ),
        "cf_prompt": (
            "After {sender}, {recipient}, and {distractor} {activity} at {place}, "
            "{recipient} gave the {object_name} to {sender}. "
            "Who received the {object_name}?\n"
            "Answer:"
        ),
    },
    {
        "template_id": "handed_after_scene",
        "prompt": (
            "While {sender} and {recipient} were visiting {place}, {distractor} walked ahead. "
            "A moment later, {sender} handed the {object_name} to {recipient}. "
            "Who got the {object_name}?\n"
            "Answer:"
        ),
        "cf_prompt": (
            "While {sender} and {recipient} were visiting {place}, {distractor} walked ahead. "
            "A moment later, {recipient} handed the {object_name} to {sender}. "
            "Who got the {object_name}?\n"
            "Answer:"
        ),
    },
    {
        "template_id": "mailed_after_discussion",
        "prompt": (
            "At {place}, {sender}, {recipient}, and {distractor} talked for a while. "
            "Before leaving, {sender} mailed the {object_name} to {recipient}. "
            "Who received the {object_name}?\n"
            "Answer:"
        ),
        "cf_prompt": (
            "At {place}, {sender}, {recipient}, and {distractor} talked for a while. "
            "Before leaving, {recipient} mailed the {object_name} to {sender}. "
            "Who received the {object_name}?\n"
            "Answer:"
        ),
    },
    {
        "template_id": "brought_after_arrival",
        "prompt": (
            "When {sender}, {recipient}, and {distractor} arrived at {place}, they compared notes. "
            "Then {sender} brought the {object_name} over to {recipient}. "
            "Who ended up with the {object_name}?\n"
            "Answer:"
        ),
        "cf_prompt": (
            "When {sender}, {recipient}, and {distractor} arrived at {place}, they compared notes. "
            "Then {recipient} brought the {object_name} over to {sender}. "
            "Who ended up with the {object_name}?\n"
            "Answer:"
        ),
    },
]

TOKEN_POSITION_ALIASES = {
    "answer_onset": "answer_start",
    "pre_answer": "answer_start",
}


def _find_last_non_whitespace_token(offsets: list[tuple[int, int]], text: str) -> int:
    stripped = text.rstrip()
    if not stripped:
        return -1

    char_idx = len(stripped) - 1
    for token_idx, (start, end) in enumerate(offsets):
        if start <= char_idx < end:
            return token_idx
    return -1


def _find_last_non_whitespace_char(text: str) -> int:
    stripped = text.rstrip()
    return len(stripped) - 1 if stripped else -1


def compute_token_positions(
    prompt: str,
    tokenizer,
    use_chat_template: bool = True,
) -> dict[str, int]:
    if (
        use_chat_template
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    ):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = prompt

    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    answer_char = text.rfind("Answer:")
    if answer_char < 0:
        answer_char = _find_last_non_whitespace_char(text)

    answer_pos = -1
    if answer_char >= 0:
        for token_idx, (start, end) in enumerate(offsets):
            if start <= answer_char < end:
                answer_pos = token_idx
                break

    generation_boundary = _find_last_non_whitespace_token(offsets, text)
    if answer_pos < 0:
        answer_pos = generation_boundary

    positions = {
        "answer_start": answer_pos,
        "generation_boundary": generation_boundary,
        "seq_len": len(encoding["input_ids"]),
    }
    for alias, canonical in TOKEN_POSITION_ALIASES.items():
        positions[alias] = positions[canonical]
    return positions


def stable_sample_key(sample: dict[str, Any]) -> str:
    return ":".join(
        [
            sample["template_id"],
            sample["sender"],
            sample["recipient"],
            sample["distractor"],
            sample["object_name"],
            sample["place"],
            sample["activity"],
        ]
    )


def estimate_unique_support_size() -> int:
    return len(TEMPLATES) * len(OBJECTS) * len(PLACES) * len(ACTIVITIES) * len(NAMES) * (len(NAMES) - 1) * (len(NAMES) - 2)


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
) -> dict[str, Any]:
    sender, recipient, distractor = rng.sample(NAMES, 3)
    object_name = rng.choice(OBJECTS)
    place = rng.choice(PLACES)
    activity = rng.choice(ACTIVITIES)
    template = rng.choice(TEMPLATES)

    prompt = template["prompt"].format(
        sender=sender,
        recipient=recipient,
        distractor=distractor,
        object_name=object_name,
        place=place,
        activity=activity,
    )
    cf_prompt = template["cf_prompt"].format(
        sender=sender,
        recipient=recipient,
        distractor=distractor,
        object_name=object_name,
        place=place,
        activity=activity,
    )

    return {
        "sample_id": f"ioi_{dataset_seed}_{sample_index:05d}",
        "task_version": TASK_VERSION,
        "task_family": "indirect_object_identification",
        "template_id": template["template_id"],
        "sender": sender,
        "recipient": recipient,
        "distractor": distractor,
        "object_name": object_name,
        "place": place,
        "activity": activity,
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "gold_answer": recipient,
        "cf_answer": sender,
        "valid_output_symbols": list(NAMES),
        "char_positions": {
            "answer_start": prompt.rfind("Answer:"),
        },
    }


def generate_unique_dataset(
    *,
    n_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if n_samples <= 0:
        return []

    rng = random.Random(seed)
    dataset = []
    seen = set()
    attempts = 0
    max_attempts = max(1000, n_samples * 50)

    while len(dataset) < n_samples:
        if attempts >= max_attempts:
            raise RuntimeError(f"Could not sample {n_samples} unique IOI items after {attempts} attempts")
        sample = generate_sample(rng, sample_index=attempts, dataset_seed=seed)
        key = stable_sample_key(sample)
        attempts += 1
        if key in seen:
            continue
        seen.add(key)
        dataset.append(sample)

    return dataset


def generate_dataset(*, n_samples: int, seed: int) -> list[dict[str, Any]]:
    return generate_unique_dataset(n_samples=n_samples, seed=seed)


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if train_total_samples <= 0 or test_samples <= 0:
        raise ValueError("train_total_samples and test_samples must both be positive")

    capacity = estimate_unique_support_size()
    if train_total_samples + test_samples > capacity:
        raise ValueError(
            f"Requested {train_total_samples + test_samples} disjoint IOI samples, but support is only {capacity}"
        )

    test_data = generate_unique_dataset(n_samples=test_samples, seed=split_seed)
    test_keys = {stable_sample_key(sample) for sample in test_data}

    rng = random.Random(split_seed + 1)
    train_data: list[dict[str, Any]] = []
    train_keys: set[str] = set()
    attempts = 0
    max_attempts = max(1000, train_total_samples * 20)

    while len(train_data) < train_total_samples:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Could not sample {train_total_samples} disjoint IOI train items after {attempts} attempts"
            )
        sample = generate_sample(rng, sample_index=attempts, dataset_seed=split_seed + 1)
        key = stable_sample_key(sample)
        attempts += 1
        if key in test_keys or key in train_keys:
            continue
        train_keys.add(key)
        train_data.append(sample)

    metadata = {
        "mode": "disjoint_random_support",
        "estimated_support_size": capacity,
        "test_samples": len(test_data),
        "train_total_samples": len(train_data),
        "train_unique_samples": len(train_keys),
        "overlap_unique_samples": 0,
        "split_seed": split_seed,
        "task_version": TASK_VERSION,
    }
    return train_data, test_data, metadata
