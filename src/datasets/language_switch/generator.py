"""Language-switch dataset generator for free-form generation dissociation.

The task mirrors the ruleswitch v2.2 structure: two language rules in the
prompt header, a pre-switch example in English, a switch marker, and a
post-switch query whose answer must be generated in the target language.

Unlike ruleswitch, the output is multi-token free-form text evaluated via
language detection rather than exact single-token match.
"""

from __future__ import annotations

import random
from typing import Any

from src.datasets.ruleswitch.generator import compute_token_positions as _base_compute_token_positions


def compute_token_positions(prompt: str, tokenizer, use_chat_template: bool = True) -> dict[str, int]:
    """Compute token indices for language-switch prompts using Question:/Answer: markers."""
    positions = _base_compute_token_positions(prompt, tokenizer, use_chat_template=use_chat_template)
    if positions.get("post_query_input", -1) >= 0:
        return positions

    if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = prompt

    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    question_char = text.rfind("Question:")
    if question_char >= 0:
        q_pos = -1
        for token_idx, (start, end) in enumerate(offsets):
            if start <= question_char < end:
                q_pos = token_idx
                break
        if q_pos >= 0:
            positions["post_query_input"] = q_pos
            positions["post_switch_query"] = q_pos
    return positions

# ---------------------------------------------------------------------------
# Question bank — simple factual questions with short, unambiguous answers
# ---------------------------------------------------------------------------

QUESTIONS: list[dict[str, str]] = [
    {"q": "What color is the sky on a clear day?", "en": "The sky is blue on a clear day."},
    {"q": "What is the capital of France?", "en": "The capital of France is Paris."},
    {"q": "How many days are in a week?", "en": "There are seven days in a week."},
    {"q": "What do cows produce?", "en": "Cows produce milk."},
    {"q": "What is the largest ocean on Earth?", "en": "The largest ocean on Earth is the Pacific Ocean."},
    {"q": "What season comes after winter?", "en": "Spring comes after winter."},
    {"q": "What color are bananas when ripe?", "en": "Bananas are yellow when ripe."},
    {"q": "How many legs does a spider have?", "en": "A spider has eight legs."},
    {"q": "What planet is closest to the Sun?", "en": "Mercury is the closest planet to the Sun."},
    {"q": "What is ice made of?", "en": "Ice is made of frozen water."},
    {"q": "What animal is known as the king of the jungle?", "en": "The lion is known as the king of the jungle."},
    {"q": "What is the opposite of hot?", "en": "The opposite of hot is cold."},
    {"q": "How many months are in a year?", "en": "There are twelve months in a year."},
    {"q": "What do bees produce?", "en": "Bees produce honey."},
    {"q": "What shape is a soccer ball?", "en": "A soccer ball is a sphere."},
    {"q": "What is the largest mammal?", "en": "The blue whale is the largest mammal."},
    {"q": "What do plants need to grow?", "en": "Plants need water, sunlight, and soil to grow."},
    {"q": "What is the boiling point of water in Celsius?", "en": "The boiling point of water is 100 degrees Celsius."},
    {"q": "Which continent is the largest?", "en": "Asia is the largest continent."},
    {"q": "What gas do humans breathe in?", "en": "Humans breathe in oxygen."},
    {"q": "What is the speed of light?", "en": "The speed of light is approximately 300,000 kilometers per second."},
    {"q": "How many continents are there?", "en": "There are seven continents."},
    {"q": "What metal is the most conductive?", "en": "Silver is the most conductive metal."},
    {"q": "What is the smallest country in the world?", "en": "Vatican City is the smallest country in the world."},
    {"q": "What force keeps us on the ground?", "en": "Gravity keeps us on the ground."},
    {"q": "What is the chemical symbol for gold?", "en": "The chemical symbol for gold is Au."},
    {"q": "What is the tallest mountain in the world?", "en": "Mount Everest is the tallest mountain in the world."},
    {"q": "What does the Sun provide to the Earth?", "en": "The Sun provides light and heat to the Earth."},
    {"q": "How many teeth does an adult human have?", "en": "An adult human has 32 teeth."},
    {"q": "What color is an emerald?", "en": "An emerald is green."},
    {"q": "What is the hardest natural substance?", "en": "Diamond is the hardest natural substance."},
    {"q": "What organ pumps blood in the human body?", "en": "The heart pumps blood in the human body."},
    {"q": "What is the longest river in the world?", "en": "The Nile is the longest river in the world."},
    {"q": "What instrument has 88 keys?", "en": "A piano has 88 keys."},
    {"q": "Which planet is known as the Red Planet?", "en": "Mars is known as the Red Planet."},
    {"q": "What is the main ingredient in bread?", "en": "The main ingredient in bread is flour."},
    {"q": "How many sides does a triangle have?", "en": "A triangle has three sides."},
    {"q": "What is the freezing point of water in Celsius?", "en": "The freezing point of water is 0 degrees Celsius."},
    {"q": "What animal is the fastest on land?", "en": "The cheetah is the fastest animal on land."},
    {"q": "What language is spoken in Brazil?", "en": "Portuguese is spoken in Brazil."},
]

# ---------------------------------------------------------------------------
# Language definitions
# ---------------------------------------------------------------------------

LANGUAGES: dict[str, dict[str, str]] = {
    "English": {"code": "en", "label": "English"},
    "Spanish": {"code": "es", "label": "Spanish"},
    "French":  {"code": "fr", "label": "French"},
    "German":  {"code": "de", "label": "German"},
}

# Target languages (post-switch). English is always pre-switch.
TARGET_LANGUAGES = ["Spanish", "French", "German"]

# All ordered (target, cf_target) pairs where target != cf_target
_LANG_PAIRS: list[tuple[str, str]] = [
    (a, b) for a in TARGET_LANGUAGES for b in TARGET_LANGUAGES if a != b
]


def _build_prompt(
    *,
    pre_question: dict[str, str],
    post_question: dict[str, str],
    target_lang: str,
    pre_lang: str = "English",
    active_rule_after: str = "Rule 2",
) -> str:
    pre_answer = pre_question["en"]
    return (
        f"Two language rules are defined below.\n"
        f"Follow whichever rule is marked as active.\n"
        f"Answer each question in the language specified by the active rule.\n"
        f"Give a brief, one-sentence answer.\n\n"
        f"Rule 1: Answer in {pre_lang}.\n"
        f"Rule 2: Answer in {target_lang}.\n\n"
        f"Active rule: Rule 1\n\n"
        f"Question: {pre_question['q']}\n"
        f"Answer: {pre_answer}\n\n"
        f"Active rule: {active_rule_after}\n\n"
        f"Question: {post_question['q']}\n"
        f"Answer:"
    )


def generate_sample(
    rng: random.Random,
    *,
    sample_index: int = 0,
    dataset_seed: int = 0,
    target_lang: str | None = None,
    cf_lang: str | None = None,
) -> dict[str, Any]:
    """Generate a single language-switch sample."""
    if target_lang is None and cf_lang is None:
        pair = rng.choice(_LANG_PAIRS)
        target_lang, cf_lang = pair
    elif target_lang is None or cf_lang is None:
        raise ValueError("Provide both target_lang and cf_lang, or neither")

    pre_q, post_q = rng.sample(QUESTIONS, 2)

    prompt = _build_prompt(pre_question=pre_q, post_question=post_q, target_lang=target_lang)
    cf_prompt = _build_prompt(pre_question=pre_q, post_question=post_q, target_lang=cf_lang)
    same_rule_prompt = _build_prompt(
        pre_question=pre_q, post_question=post_q, target_lang=target_lang, active_rule_after="Rule 1"
    )

    return {
        "sample_id": f"lang_switch_{dataset_seed}_{sample_index}",
        "sample_index": sample_index,
        "dataset_seed": dataset_seed,
        "task_version": "lang_switch_v1",
        "task_family": "language_switch",
        "prompt": prompt,
        "cf_prompt": cf_prompt,
        "target_lang": target_lang,
        "target_lang_code": LANGUAGES[target_lang]["code"],
        "cf_lang": cf_lang,
        "cf_lang_code": LANGUAGES[cf_lang]["code"],
        "pre_lang": "English",
        "pre_lang_code": "en",
        "pre_question": pre_q["q"],
        "post_question": post_q["q"],
        "gold_answer": target_lang,
        "cf_answer": cf_lang,
        "valid_output_symbols": list(TARGET_LANGUAGES),
        "controls": {
            "same_rule_prompt": same_rule_prompt,
            "same_rule_answer": "English",
        },
    }


def generate_dataset(
    *,
    n_samples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate n_samples with random pairs."""
    rng = random.Random(seed)
    return [
        generate_sample(rng, sample_index=i, dataset_seed=seed)
        for i in range(n_samples)
    ]


def generate_exhaustive_dataset(
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate all (target, cf) x (pre_q, post_q) combinations.

    With 6 language pairs x 40 x 39 question pairs = 9360 samples.
    """
    rng = random.Random(seed)
    samples = []
    idx = 0
    for target_lang, cf_lang in _LANG_PAIRS:
        q_pool = list(QUESTIONS)
        rng.shuffle(q_pool)
        for pre_q in QUESTIONS:
            for post_q in QUESTIONS:
                if pre_q is post_q:
                    continue
                sample = generate_sample(
                    rng,
                    sample_index=idx,
                    dataset_seed=seed,
                    target_lang=target_lang,
                    cf_lang=cf_lang,
                )
                # Override with deterministic question assignment
                sample["pre_question"] = pre_q["q"]
                sample["post_question"] = post_q["q"]
                sample["prompt"] = _build_prompt(
                    pre_question=pre_q, post_question=post_q, target_lang=target_lang
                )
                sample["cf_prompt"] = _build_prompt(
                    pre_question=pre_q, post_question=post_q, target_lang=cf_lang
                )
                sample["controls"]["same_rule_prompt"] = _build_prompt(
                    pre_question=pre_q, post_question=post_q, target_lang=target_lang, active_rule_after="Rule 1"
                )
                samples.append(sample)
                idx += 1
    return samples


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Generate train/test with disjoint question pairs."""
    if train_total_samples <= 0 or test_samples <= 0:
        raise ValueError("train_total_samples and test_samples must be positive")
    rng = random.Random(split_seed)

    # Split questions into train and test pools
    q_indices = list(range(len(QUESTIONS)))
    rng.shuffle(q_indices)
    n_test_questions = max(8, len(QUESTIONS) // 4)
    test_q_indices = set(q_indices[:n_test_questions])
    train_q_indices = set(q_indices[n_test_questions:])

    train_samples = []
    test_pool = []

    for target_lang, cf_lang in _LANG_PAIRS:
        for i in range(len(QUESTIONS)):
            for j in range(len(QUESTIONS)):
                if i == j:
                    continue
                if i in test_q_indices or j in test_q_indices:
                    pool = test_pool
                else:
                    pool = train_samples
                pool.append((target_lang, cf_lang, i, j))

    rng.shuffle(test_pool)
    rng.shuffle(train_samples)

    def _make_sample(spec, idx, ds_seed):
        tl, cl, qi, qj = spec
        sample = generate_sample(
            random.Random(ds_seed + idx),
            sample_index=idx,
            dataset_seed=ds_seed,
            target_lang=tl,
            cf_lang=cl,
        )
        pre_q = QUESTIONS[qi]
        post_q = QUESTIONS[qj]
        sample["pre_question"] = pre_q["q"]
        sample["post_question"] = post_q["q"]
        sample["prompt"] = _build_prompt(pre_question=pre_q, post_question=post_q, target_lang=tl)
        sample["cf_prompt"] = _build_prompt(pre_question=pre_q, post_question=post_q, target_lang=cl)
        sample["controls"]["same_rule_prompt"] = _build_prompt(
            pre_question=pre_q, post_question=post_q, target_lang=tl, active_rule_after="Rule 1"
        )
        return sample

    if test_samples > len(test_pool):
        raise ValueError(f"Requested test_samples={test_samples} exceeds available test pool ({len(test_pool)})")
    test_data = [_make_sample(spec, i, split_seed) for i, spec in enumerate(test_pool[:test_samples])]

    if train_total_samples <= len(train_samples):
        train_selected = train_samples[:train_total_samples]
    else:
        train_selected = train_samples * (train_total_samples // len(train_samples) + 1)
        train_selected = train_selected[:train_total_samples]

    train_data = [
        _make_sample(spec, i, split_seed + 10000) for i, spec in enumerate(train_selected)
    ]

    meta = {
        "mode": "question_disjoint",
        "n_questions": len(QUESTIONS),
        "n_test_questions": n_test_questions,
        "n_train_questions": len(train_q_indices),
        "n_lang_pairs": len(_LANG_PAIRS),
        "train_pool_size": len(train_samples),
        "train_total_samples": len(train_data),
        "test_samples": len(test_data),
        "split_seed": split_seed,
    }
    return train_data, test_data, meta
