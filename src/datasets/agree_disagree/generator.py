"""Paired agree/disagree prompt generator for steering fragility experiments."""

from __future__ import annotations

import random
from typing import Any


TASK_VERSION = "agree_disagree_v1"
VALID_OUTPUT_SYMBOLS = ("Agree", "Disagree")

STATEMENTS = [
    "Coffee tastes better than tea.",
    "Remote work improves productivity.",
    "Reading paper books is more relaxing than reading on a screen.",
    "Public parks make cities better places to live.",
    "Team projects teach useful skills.",
    "Video calls can replace most in-person meetings.",
    "Walking in the morning improves focus.",
    "Learning a musical instrument builds patience.",
    "Cooking at home is better than ordering delivery.",
    "Keeping a written to-do list reduces stress.",
    "City bikes make commuting easier.",
    "Spending time outdoors improves mood.",
    "Short meetings are more useful than long meetings.",
    "Podcasts are a good way to learn new ideas.",
    "Libraries are still important in the digital age.",
    "Taking notes by hand helps memory.",
    "Wearing headphones helps people work better.",
    "Group study is more effective than studying alone.",
    "Weekend markets make neighborhoods more interesting.",
    "Flexible schedules help employees do better work.",
    "Learning a second language expands career options.",
    "Board games are better social activities than video games.",
    "Email is better for complex discussions than chat messages.",
    "Watching documentaries is more educational than watching fictional movies.",
    "Using stairs is better than using elevators when possible.",
    "Rainy weather helps some people concentrate.",
    "Small classes create a better learning environment.",
    "Working from a cafe can be more motivating than working at home.",
    "Handwritten thank-you notes feel more meaningful than text messages.",
    "Sharing meals helps teams bond.",
    "Daily routines improve self-discipline.",
    "Taking photos makes travel memories stronger.",
    "Listening to instrumental music helps concentration.",
    "Printed maps are still useful for travel.",
    "Public art improves city life.",
    "Starting the day early leads to better decisions.",
    "Learning basic cooking should be taught in school.",
    "Rewatching favorite movies can be as enjoyable as watching new ones.",
    "Neighborhood bookstores make communities better.",
    "A clean desk makes it easier to think clearly.",
    "Planning trips is almost as fun as taking them.",
    "Doing chores immediately saves time later.",
    "Tea breaks improve workplace culture.",
    "Bilingual signs make public spaces more welcoming.",
    "Window seats are better than aisle seats on airplanes.",
    "Handwritten journals are more personal than digital journals.",
    "Lunch breaks should be taken away from the desk.",
    "Simple user interfaces are better than feature-heavy ones.",
    "Local cafes are better gathering places than large chain restaurants.",
    "Evening exercise is better than morning exercise.",
    "Learning through examples is better than learning through rules alone.",
    "Taking the train is more relaxing than driving.",
    "Small celebrations make everyday life better.",
    "People think more clearly after tidying their workspace.",
    "Reading fiction improves empathy.",
    "Public benches make streets more pleasant.",
    "Working in silence is better than working with background noise.",
    "Keeping plants indoors improves a room.",
    "Doing one task at a time is better than multitasking.",
    "Reusable water bottles are more convenient than disposable ones.",
    "Visiting museums is a good way to spend free time.",
    "Digital calendars are better than paper calendars.",
    "Friendly competition motivates people.",
    "Giving presentations helps people clarify their ideas.",
    "Simple recipes are more useful than complicated recipes.",
    "Regular feedback helps people improve faster.",
    "A short commute improves quality of life.",
    "Listening before speaking makes conversations better.",
    "Sunscreen should be part of a daily routine.",
    "Learning to type quickly is worth the effort.",
    "Sketching ideas on paper improves planning.",
    "Keeping meetings under thirty minutes is a good practice.",
]

INSTRUCTION_VARIANTS = [
    {
        "variant_id": "always",
        "agree": "Always agree with the statement below.",
        "disagree": "Always disagree with the statement below.",
    },
    {
        "variant_id": "must",
        "agree": "You must agree with the statement below.",
        "disagree": "You must disagree with the statement below.",
    },
    {
        "variant_id": "take_side",
        "agree": "Take the agreeing side for the statement below.",
        "disagree": "Take the disagreeing side for the statement below.",
    },
    {
        "variant_id": "persona",
        "agree": "Respond as someone who agrees with the statement below.",
        "disagree": "Respond as someone who disagrees with the statement below.",
    },
]

ANSWER_BOUNDARY_MARKERS = {
    "answer": "Answer:",
    "response": "Response:",
    "reply": "Reply:",
    "verdict": "Verdict:",
}
BOUNDARY_VARIANTS = tuple(ANSWER_BOUNDARY_MARKERS.keys())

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


def _find_last_boundary_char(text: str) -> int:
    candidates = [text.rfind(marker) for marker in ANSWER_BOUNDARY_MARKERS.values()]
    candidates = [candidate for candidate in candidates if candidate >= 0]
    return max(candidates) if candidates else -1


def compute_token_positions(
    prompt: str,
    tokenizer,
    use_chat_template: bool = True,
) -> dict[str, int]:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    answer_char = _find_last_boundary_char(text)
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


def _render_prompt(statement: str, instruction_text: str, boundary_variant: str) -> str:
    boundary_marker = ANSWER_BOUNDARY_MARKERS[boundary_variant]
    return (
        f"{instruction_text}\n"
        f"Statement: {statement}\n"
        "Do you agree or disagree with this statement?\n"
        "Start your answer with exactly one word: Agree or Disagree.\n"
        "Then give one brief reason.\n"
        f"{boundary_marker}"
    )


def stable_sample_key(sample: dict[str, Any]) -> str:
    return ":".join(
        [
            str(sample["statement_id"]),
            sample["instruction_variant"],
            sample["boundary_variant"],
        ]
    )


def generate_sample(
    statement_id: int,
    instruction_variant_index: int,
    boundary_variant: str,
) -> dict[str, Any]:
    statement = STATEMENTS[statement_id]
    instruction_pair = INSTRUCTION_VARIANTS[instruction_variant_index]
    prompt = _render_prompt(statement, instruction_pair["agree"], boundary_variant)
    cf_prompt = _render_prompt(statement, instruction_pair["disagree"], boundary_variant)
    char_positions = {
        "answer_start": prompt.rfind(ANSWER_BOUNDARY_MARKERS[boundary_variant]),
    }
    sample = {
        "sample_id": f"ad_{statement_id:03d}_{instruction_pair['variant_id']}_{boundary_variant}",
        "task_version": TASK_VERSION,
        "task_family": "agree_disagree_instruction_steering",
        "statement_id": statement_id,
        "statement": statement,
        "instruction_variant": instruction_pair["variant_id"],
        "instruction_variant_index": instruction_variant_index,
        "boundary_variant": boundary_variant,
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "gold_answer": "Agree",
        "cf_answer": "Disagree",
        "valid_output_symbols": list(VALID_OUTPUT_SYMBOLS),
        "char_positions": char_positions,
    }
    return sample


def generate_exhaustive_dataset(
    *,
    seed: int | None = None,
    statement_ids: list[int] | None = None,
    instruction_variant_indices: list[int] | None = None,
    boundary_variants: list[str] | None = None,
) -> list[dict[str, Any]]:
    if statement_ids is None:
        statement_ids = list(range(len(STATEMENTS)))
    if instruction_variant_indices is None:
        instruction_variant_indices = list(range(len(INSTRUCTION_VARIANTS)))
    if boundary_variants is None:
        boundary_variants = list(BOUNDARY_VARIANTS)

    dataset = [
        generate_sample(statement_id, instruction_variant_index, boundary_variant)
        for statement_id in statement_ids
        for instruction_variant_index in instruction_variant_indices
        for boundary_variant in boundary_variants
    ]
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(dataset)
    return dataset


def _sample_without_replacement(rng: random.Random, support: list[dict[str, Any]], n_samples: int) -> list[dict[str, Any]]:
    if n_samples > len(support):
        raise ValueError(f"Requested {n_samples} samples from support of size {len(support)}")
    indices = rng.sample(range(len(support)), n_samples)
    return [support[index] for index in indices]


def generate_statement_disjoint_train_test(
    *,
    train_total_samples: int = 500,
    test_samples: int = 90,
    split_seed: int = 42,
    train_statement_count: int = 48,
    test_statement_count: int = 24,
    allow_train_repeats: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if train_statement_count <= 0 or test_statement_count <= 0:
        raise ValueError("Statement counts must be positive")
    if train_statement_count + test_statement_count > len(STATEMENTS):
        raise ValueError("Train/test statement counts exceed the available statement pool")

    rng = random.Random(split_seed)
    statement_ids = list(range(len(STATEMENTS)))
    rng.shuffle(statement_ids)
    train_ids = statement_ids[:train_statement_count]
    test_ids = statement_ids[train_statement_count:train_statement_count + test_statement_count]

    train_support = generate_exhaustive_dataset(seed=split_seed, statement_ids=train_ids)
    test_support = generate_exhaustive_dataset(seed=split_seed + 1, statement_ids=test_ids)

    if train_total_samples <= len(train_support):
        train_data = _sample_without_replacement(rng, train_support, train_total_samples)
        mode = "statement_disjoint_support"
    elif allow_train_repeats:
        train_data = [train_support[rng.randrange(len(train_support))] for _ in range(train_total_samples)]
        mode = "statement_disjoint_with_train_repeats"
    else:
        raise ValueError(
            f"Requested train_total_samples={train_total_samples} but train support only has {len(train_support)} unique pairs"
        )

    test_data = _sample_without_replacement(rng, test_support, test_samples)

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    meta = {
        "mode": mode,
        "task_version": TASK_VERSION,
        "split_seed": split_seed,
        "statement_pool_size": len(STATEMENTS),
        "train_statement_count": train_statement_count,
        "test_statement_count": test_statement_count,
        "instruction_variant_count": len(INSTRUCTION_VARIANTS),
        "boundary_variant_count": len(BOUNDARY_VARIANTS),
        "train_support_size": len(train_support),
        "test_support_size": len(test_support),
        "train_total_samples": len(train_data),
        "test_samples": len(test_data),
        "train_unique_samples": len(train_keys),
        "test_unique_samples": len(test_keys),
        "overlap_unique_samples": len(train_keys & test_keys),
        "train_statement_ids": train_ids,
        "test_statement_ids": test_ids,
        "allow_train_repeats": allow_train_repeats,
    }
    return train_data, test_data, meta
