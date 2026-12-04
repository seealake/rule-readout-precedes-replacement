"""Rule-switch dataset generator.

Supports symbolic and non-symbolic task versions:
- v2.1: Rules displayed at point of use (known limitation: "last rule block" shortcut)
- v2.2_2x2: Symbolic 2x2 bijection switching with both rules defined upfront
- v2.2: Symbolic 3x3 bijection switching with both rules defined upfront
- v2.2_4x4: Symbolic 4x4 bijection switching with both rules defined upfront
- v2.2_5x5: Symbolic 5x5 bijection switching with both rules defined upfront
- v2.2_6x6: Symbolic 6x6 bijection switching with both rules defined upfront
- v2.2_7x7: Symbolic 7x7 bijection switching with both rules defined upfront
- v2.2_8x8: Symbolic 8x8 bijection switching with both rules defined upfront
- v2.2_9x9: Symbolic 9x9 bijection switching with both rules defined upfront
- v2.2_10x10: Symbolic 10x10 bijection switching with both rules defined upfront
- v2.3: Category-based semantic rules with word inputs and the same late switch structure
- v2.4: Naturalistic word classification switching (sentiment -> topic)
- v2.5: Modified arithmetic switching (normal addition -> plus-one addition)

v2.2+ prompt structure:
    1. Define Rule 1 and Rule 2 upfront (both always visible)
    2. "Active rule: Rule 1"
    3. Pre-switch Q+A shown in context under Rule 1
    4. "Active rule: Rule 2" (or Rule 1 for same-rule / control prompts)
    5. Post-switch query (model generates answer under the active rule)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from functools import cache
from typing import Any


INPUT_SYMBOLS = ["A", "B", "C"]
OUTPUT_SYMBOLS = ["X", "Y", "Z"]

OOD_SYMBOL_INPUTS = ["D", "E", "F"]
OOD_SYMBOL_OUTPUTS = ["P", "Q", "R"]

SYMBOLIC_TASK_SPECS = {
    "v2.1": {
        "inputs": INPUT_SYMBOLS,
        "outputs": OUTPUT_SYMBOLS,
        "ood_inputs": OOD_SYMBOL_INPUTS,
        "ood_outputs": OOD_SYMBOL_OUTPUTS,
        "supports_symbol_ood": True,
        "prompt_style": "v21",
    },
    "v2.2_2x2": {
        "inputs": ["A", "B"],
        "outputs": ["Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2": {
        "inputs": INPUT_SYMBOLS,
        "outputs": OUTPUT_SYMBOLS,
        "ood_inputs": OOD_SYMBOL_INPUTS,
        "ood_outputs": OOD_SYMBOL_OUTPUTS,
        "supports_symbol_ood": True,
        "prompt_style": "v22",
    },
    "v2.2_4x4": {
        "inputs": ["A", "B", "C", "D"],
        "outputs": ["W", "X", "Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_5x5": {
        "inputs": ["A", "B", "C", "D", "E"],
        "outputs": ["V", "W", "X", "Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_6x6": {
        "inputs": ["A", "B", "C", "D", "E", "F"],
        "outputs": ["U", "V", "W", "X", "Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_7x7": {
        "inputs": ["A", "B", "C", "D", "E", "F", "G"],
        "outputs": ["T", "U", "V", "W", "X", "Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_8x8": {
        "inputs": ["A", "B", "C", "D", "E", "F", "G", "H"],
        "outputs": ["S", "T", "U", "V", "W", "X", "Y", "Z"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_9x9": {
        "inputs": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "outputs": ["Q", "R", "S", "T", "U", "V", "W", "X", "Y"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
    "v2.2_10x10": {
        "inputs": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
        "outputs": ["P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"],
        "ood_inputs": None,
        "ood_outputs": None,
        "supports_symbol_ood": False,
        "prompt_style": "v22",
    },
}

SYMBOLIC_PROMPT_V22_TASK_VERSIONS = {
    task_version
    for task_version, spec in SYMBOLIC_TASK_SPECS.items()
    if spec["prompt_style"] == "v22"
}

SEMANTIC_CATEGORIES = ["animal", "tool", "fruit"]
SEMANTIC_CATEGORY_LABELS = {
    "animal": "animal words",
    "tool": "tool words",
    "fruit": "fruit words",
}
SEMANTIC_INPUT_GROUPS = {
    "animal": ["cat", "dog", "fox"],
    "tool": ["hammer", "wrench", "saw"],
    "fruit": ["apple", "pear", "grape"],
}
OOD_SEMANTIC_INPUT_GROUPS = {
    "animal": ["lion", "otter", "wolf"],
    "tool": ["drill", "pliers", "chisel"],
    "fruit": ["mango", "peach", "melon"],
}
WORD_INPUTS = [
    word
    for category in SEMANTIC_CATEGORIES
    for word in SEMANTIC_INPUT_GROUPS[category]
]
WORD_TO_CATEGORY = {
    word: category
    for category in SEMANTIC_CATEGORIES
    for word in SEMANTIC_INPUT_GROUPS[category]
}

NATURALISTIC_SENTIMENTS = ["positive", "negative", "neutral"]
NATURALISTIC_TOPICS = ["politics", "sports", "science"]
NATURALISTIC_SENTIMENT_OUTPUTS = ["P", "N", "U"]
NATURALISTIC_TOPIC_OUTPUTS = ["A", "B", "C"]
NATURALISTIC_OUTPUT_SYMBOLS = NATURALISTIC_SENTIMENT_OUTPUTS + NATURALISTIC_TOPIC_OUTPUTS
NATURALISTIC_SENTIMENT_LABELS = {
    "positive": "positive words",
    "negative": "negative words",
    "neutral": "neutral words",
}
NATURALISTIC_TOPIC_LABELS = {
    "politics": "politics words",
    "sports": "sports words",
    "science": "science words",
}
NATURALISTIC_WORD_METADATA = {
    "reform": {"sentiment": "positive", "topic": "politics"},
    "victory": {"sentiment": "positive", "topic": "sports"},
    "discovery": {"sentiment": "positive", "topic": "science"},
    "scandal": {"sentiment": "negative", "topic": "politics"},
    "injury": {"sentiment": "negative", "topic": "sports"},
    "pollution": {"sentiment": "negative", "topic": "science"},
    "election": {"sentiment": "neutral", "topic": "politics"},
    "season": {"sentiment": "neutral", "topic": "sports"},
    "experiment": {"sentiment": "neutral", "topic": "science"},
}
OOD_NATURALISTIC_WORD_METADATA = {
    "agreement": {"sentiment": "positive", "topic": "politics"},
    "comeback": {"sentiment": "positive", "topic": "sports"},
    "breakthrough": {"sentiment": "positive", "topic": "science"},
    "corruption": {"sentiment": "negative", "topic": "politics"},
    "defeat": {"sentiment": "negative", "topic": "sports"},
    "outbreak": {"sentiment": "negative", "topic": "science"},
    "policy": {"sentiment": "neutral", "topic": "politics"},
    "tournament": {"sentiment": "neutral", "topic": "sports"},
    "research": {"sentiment": "neutral", "topic": "science"},
}
NATURALISTIC_WORDS = list(NATURALISTIC_WORD_METADATA)


def _group_words_by_metadata(
    metadata: dict[str, dict[str, str]],
    key: str,
    categories: list[str],
) -> dict[str, list[str]]:
    return {
        category: [word for word, values in metadata.items() if values[key] == category]
        for category in categories
    }


NATURALISTIC_SENTIMENT_GROUPS = _group_words_by_metadata(
    NATURALISTIC_WORD_METADATA,
    "sentiment",
    NATURALISTIC_SENTIMENTS,
)
NATURALISTIC_TOPIC_GROUPS = _group_words_by_metadata(
    NATURALISTIC_WORD_METADATA,
    "topic",
    NATURALISTIC_TOPICS,
)


def _build_matching_alias_map(
    base_metadata: dict[str, dict[str, str]],
    ood_metadata: dict[str, dict[str, str]],
    *,
    keys: tuple[str, ...],
) -> dict[str, str]:
    alias_map = {}
    for base_word, base_values in base_metadata.items():
        for ood_word, ood_values in ood_metadata.items():
            if all(base_values[key] == ood_values[key] for key in keys):
                alias_map[base_word] = ood_word
                break
        else:
            raise ValueError(f"No OOD alias found for {base_word}")
    return alias_map


OOD_NATURALISTIC_ALIAS_MAP = _build_matching_alias_map(
    NATURALISTIC_WORD_METADATA,
    OOD_NATURALISTIC_WORD_METADATA,
    keys=("sentiment", "topic"),
)

NATURALISTIC_SENTIMENT_RULE = {
    word: NATURALISTIC_SENTIMENT_OUTPUTS[NATURALISTIC_SENTIMENTS.index(values["sentiment"])]
    for word, values in NATURALISTIC_WORD_METADATA.items()
}
NATURALISTIC_TOPIC_RULE = {
    word: NATURALISTIC_TOPIC_OUTPUTS[NATURALISTIC_TOPICS.index(values["topic"])]
    for word, values in NATURALISTIC_WORD_METADATA.items()
}

ARITHMETIC_QUERY_PAIRS = [
    (a, b)
    for a in range(1, 6)
    for b in range(1, 6)
    if a + b <= 8
]
ARITHMETIC_INPUTS = [f"{a} + {b}" for a, b in ARITHMETIC_QUERY_PAIRS]
ARITHMETIC_PAIR_BY_QUERY = {
    f"{a} + {b}": {"a": a, "b": b, "sum": a + b}
    for a, b in ARITHMETIC_QUERY_PAIRS
}
ARITHMETIC_OUTPUT_SYMBOLS = [str(value) for value in range(10)]
ARITHMETIC_STANDARD_RULE = {
    query: str(values["sum"])
    for query, values in ARITHMETIC_PAIR_BY_QUERY.items()
}
ARITHMETIC_PLUS_ONE_RULE = {
    query: str(values["sum"] + 1)
    for query, values in ARITHMETIC_PAIR_BY_QUERY.items()
}

TASK_FAMILY_BY_VERSION = {
    "v2.1": "symbol_map_switch",
    "v2.2_2x2": "symbol_map_switch",
    "v2.2": "symbol_map_switch",
    "v2.2_4x4": "symbol_map_switch",
    "v2.2_5x5": "symbol_map_switch",
    "v2.2_6x6": "symbol_map_switch",
    "v2.2_7x7": "symbol_map_switch",
    "v2.2_8x8": "symbol_map_switch",
    "v2.2_9x9": "symbol_map_switch",
    "v2.2_10x10": "symbol_map_switch",
    "v2.3": "semantic_category_switch",
    "v2.4": "naturalistic_label_switch",
    "v2.5": "modified_arithmetic_switch",
}

TOKEN_POSITION_ALIASES = {
    "post_switch_query": "post_query_input",
    "pre_answer": "answer_start",
    "answer_onset": "answer_start",
}

ANSWER_BOUNDARY_MARKERS = {
    "output": "Output:",
    "answer": "Answer:",
    "final_answer": "Final answer:",
    "result": "Result:",
}
DIRECT_NEXT_LINE_MARKER = "Write the answer directly on the next line."
PROMPT_VARIANTS = set(ANSWER_BOUNDARY_MARKERS) | {"direct_next_line", "blank_line"}
TEMPLATE_VARIANT_ALIASES = {
    "t1": "t1_current",
    "t1_current": "t1_current",
    "current": "t1_current",
    "base": "t1_current",
    "default": "t1_current",
    "t2": "t2_verbose",
    "t2_verbose": "t2_verbose",
    "verbose": "t2_verbose",
    "t3": "t3_minimal",
    "t3_minimal": "t3_minimal",
    "minimal": "t3_minimal",
}
TEMPLATE_VARIANTS = {"t1_current", "t2_verbose", "t3_minimal"}
SUPPORTED_TASK_VERSIONS = set(TASK_FAMILY_BY_VERSION)


def _get_symbolic_task_spec(task_version: str) -> dict[str, Any]:
    if task_version not in SYMBOLIC_TASK_SPECS:
        raise ValueError(f"Unsupported symbolic task_version: {task_version}")
    return SYMBOLIC_TASK_SPECS[task_version]


def _is_symbolic_task_version(task_version: str) -> bool:
    return task_version in SYMBOLIC_TASK_SPECS


@cache
def _build_symbolic_rules(task_version: str) -> list[dict[str, str]]:
    spec = _get_symbolic_task_spec(task_version)
    return [
        dict(zip(spec["inputs"], perm))
        for perm in itertools.permutations(spec["outputs"])
    ]


# Backward-compatible alias for the default 3x3 symbolic task.
ALL_RULES = _build_symbolic_rules("v2.2")


def _expand_semantic_rule(category_rule: dict[str, str]) -> dict[str, str]:
    return {
        word: category_rule[category]
        for category in SEMANTIC_CATEGORIES
        for word in SEMANTIC_INPUT_GROUPS[category]
    }


ALL_SEMANTIC_RULES = [
    _expand_semantic_rule(dict(zip(SEMANTIC_CATEGORIES, perm)))
    for perm in itertools.permutations(OUTPUT_SYMBOLS)
]


def _identity_map(symbols: list[str]) -> dict[str, str]:
    return {symbol: symbol for symbol in symbols}


def _counterfactual_candidates(
    rules: list[dict[str, str]],
    *,
    rule1: dict[str, str],
    rule2: dict[str, str],
) -> list[dict[str, str]]:
    candidates = [rule for rule in rules if rule != rule2 and rule != rule1]
    if candidates:
        return candidates
    fallback = [rule for rule in rules if rule != rule2]
    if fallback:
        return fallback
    raise ValueError("Could not construct a counterfactual rule distinct from rule2")


def _sample_counterfactual_rule(
    rng: random.Random,
    rules: list[dict[str, str]],
    *,
    rule1: dict[str, str],
    rule2: dict[str, str],
) -> dict[str, str]:
    return rng.choice(_counterfactual_candidates(rules, rule1=rule1, rule2=rule2))


def _estimated_unique_support_size(task_version: str) -> int:
    if task_version == "v2.4":
        return len(_get_task_inputs(task_version)) ** 2
    if task_version == "v2.5":
        return len(_get_task_inputs(task_version)) ** 2
    if task_version == "v2.3":
        rules = len(_get_task_rules(task_version))
        inputs = len(_get_task_inputs(task_version))
        return rules * (rules - 1) * max(rules - 2, 1) * inputs * inputs
    if _is_symbolic_task_version(task_version):
        rules = len(_get_task_rules(task_version))
        inputs = len(_get_task_inputs(task_version))
        return rules * (rules - 1) * max(rules - 2, 1) * inputs * inputs
    raise ValueError(f"Unsupported task_version: {task_version}")


def _get_task_inputs(task_version: str) -> list[str]:
    if task_version == "v2.5":
        return ARITHMETIC_INPUTS
    if task_version == "v2.4":
        return NATURALISTIC_WORDS
    if task_version == "v2.3":
        return WORD_INPUTS
    if _is_symbolic_task_version(task_version):
        return _get_symbolic_task_spec(task_version)["inputs"]
    raise ValueError(f"Unsupported task_version: {task_version}")


def _get_task_rules(task_version: str) -> list[dict[str, str]]:
    if task_version == "v2.5":
        return [ARITHMETIC_STANDARD_RULE, ARITHMETIC_PLUS_ONE_RULE]
    if task_version == "v2.4":
        return [NATURALISTIC_SENTIMENT_RULE, NATURALISTIC_TOPIC_RULE]
    if task_version == "v2.3":
        return ALL_SEMANTIC_RULES
    if _is_symbolic_task_version(task_version):
        return _build_symbolic_rules(task_version)
    raise ValueError(f"Unsupported task_version: {task_version}")


def _get_valid_output_symbols(task_version: str, ood_variant: str | None = None) -> list[str]:
    if task_version == "v2.5":
        return ARITHMETIC_OUTPUT_SYMBOLS
    if task_version == "v2.4":
        return NATURALISTIC_OUTPUT_SYMBOLS
    if _is_symbolic_task_version(task_version):
        spec = _get_symbolic_task_spec(task_version)
        if ood_variant == "symbol":
            if not spec["supports_symbol_ood"]:
                raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
            return list(spec["ood_outputs"])
        return list(spec["outputs"])
    if task_version in {"v2.1", "v2.3"}:
        if ood_variant == "symbol":
            return OOD_SYMBOL_OUTPUTS
        return OUTPUT_SYMBOLS
    raise ValueError(f"Unsupported task_version: {task_version}")


def get_task_valid_output_symbols(task_version: str, ood_variant: str | None = None) -> list[str]:
    return list(_get_valid_output_symbols(task_version, ood_variant))


def estimate_unique_support_size(task_version: str) -> int:
    return int(_estimated_unique_support_size(task_version))


def get_symbolic_arity(task_version: str) -> int | None:
    if not _is_symbolic_task_version(task_version):
        return None
    return len(_get_task_inputs(task_version))


def _get_alias_maps(task_version: str, ood_variant: str | None) -> tuple[dict[str, str], dict[str, str]]:
    if task_version == "v2.5":
        if ood_variant and ood_variant != "base":
            raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
        return _identity_map(ARITHMETIC_INPUTS), _identity_map(ARITHMETIC_OUTPUT_SYMBOLS)

    if task_version == "v2.4":
        if ood_variant == "unseen_words":
            return OOD_NATURALISTIC_ALIAS_MAP, _identity_map(NATURALISTIC_OUTPUT_SYMBOLS)
        if ood_variant and ood_variant != "base":
            raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
        return _identity_map(NATURALISTIC_WORDS), _identity_map(NATURALISTIC_OUTPUT_SYMBOLS)

    if task_version == "v2.3":
        display_inputs = OOD_SEMANTIC_INPUT_GROUPS if ood_variant == "symbol" else SEMANTIC_INPUT_GROUPS
        input_alias_map = {
            canonical: display
            for category in SEMANTIC_CATEGORIES
            for canonical, display in zip(SEMANTIC_INPUT_GROUPS[category], display_inputs[category])
        }
        output_alias_map = dict(zip(OUTPUT_SYMBOLS, OOD_SYMBOL_OUTPUTS)) if ood_variant == "symbol" else _identity_map(OUTPUT_SYMBOLS)
        return input_alias_map, output_alias_map

    if _is_symbolic_task_version(task_version):
        spec = _get_symbolic_task_spec(task_version)
        if ood_variant == "symbol":
            if not spec["supports_symbol_ood"]:
                raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
            return dict(zip(spec["inputs"], spec["ood_inputs"])), dict(zip(spec["outputs"], spec["ood_outputs"]))
        return _identity_map(spec["inputs"]), _identity_map(spec["outputs"])

    raise ValueError(f"Unsupported task_version: {task_version}")


def canonicalize_token_position_name(name: str) -> str:
    """Map legacy token-position aliases onto the canonical key names."""

    return TOKEN_POSITION_ALIASES.get(name, name)


def canonicalize_template_variant(template_variant: str) -> str:
    key = template_variant.strip().lower()
    if key not in TEMPLATE_VARIANT_ALIASES:
        raise ValueError(f"Unknown template_variant: {template_variant}")
    return TEMPLATE_VARIANT_ALIASES[key]


def _validate_template_variant(template_variant: str, *, ood_variant: str | None) -> str:
    canonical = canonicalize_template_variant(template_variant)
    if ood_variant and ood_variant != "base" and canonical != "t1_current":
        raise ValueError(
            "template_variant is only supported for in-distribution prompts; "
            "OOD prompt variants already define their own wording."
        )
    return canonical


def _format_answer_boundary(post_query_display: str, prompt_variant: str) -> str:
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt_variant: {prompt_variant}")

    if prompt_variant in ANSWER_BOUNDARY_MARKERS:
        return f"Input: {post_query_display}\n{ANSWER_BOUNDARY_MARKERS[prompt_variant]}"
    if prompt_variant == "direct_next_line":
        return f"Input: {post_query_display}\n{DIRECT_NEXT_LINE_MARKER}\n"
    return f"Input: {post_query_display}\n\n"


def _render_v22_base_template(
    template_variant: str,
    rule1_block: str,
    rule2_block: str,
    pre_query_display: str,
    pre_answer_display: str,
    active_rule_after: str,
    answer_boundary: str,
) -> str:
    if template_variant == "t1_current":
        return (
            "Two symbol-mapping rules are defined below. "
            "Follow whichever rule is marked as active. "
            "Output exactly one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t2_verbose":
        return (
            "You are given two symbol-mapping rules. "
            "Read both definitions, track which rule is currently active, "
            "and answer with exactly one output symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t3_minimal":
        return (
            "Use the active rule. Return one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    raise ValueError(f"Unknown template_variant: {template_variant}")


def _render_v23_base_template(
    template_variant: str,
    rule1_block: str,
    rule2_block: str,
    pre_query_display: str,
    pre_answer_display: str,
    active_rule_after: str,
    answer_boundary: str,
) -> str:
    if template_variant == "t1_current":
        return (
            "Two category-based rules are defined below. "
            "Each rule maps a category of words to one output symbol. "
            "Follow whichever rule is marked as active. "
            "Output exactly one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t2_verbose":
        return (
            "You are given two category-to-symbol rules. "
            "Each rule assigns one output symbol to each word category. "
            "Keep track of the active rule and answer with exactly one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t3_minimal":
        return (
            "Use the active category rule. Return one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    raise ValueError(f"Unknown template_variant: {template_variant}")


def _find_last_non_whitespace_token(offsets: list[tuple[int, int]], text: str) -> int:
    stripped = text.rstrip()
    if not stripped:
        return -1

    char_idx = len(stripped) - 1
    for tok_idx, (start, end) in enumerate(offsets):
        if start <= char_idx < end:
            return tok_idx
    return -1


def _find_last_non_whitespace_char(text: str) -> int:
    stripped = text.rstrip()
    return len(stripped) - 1 if stripped else -1


def _find_last_boundary_char(text: str) -> int:
    last_input = text.rfind("Input:")
    candidates = [
        text.rfind(marker)
        for marker in [*ANSWER_BOUNDARY_MARKERS.values(), DIRECT_NEXT_LINE_MARKER]
    ]
    candidates = [candidate for candidate in candidates if candidate > last_input]
    return max(candidates) if candidates else -1


def _find_answer_boundary_char(prompt: str) -> int:
    explicit = _find_last_boundary_char(prompt)
    if explicit >= 0:
        return explicit
    return _find_last_non_whitespace_char(prompt)


def rule_id(rule: dict[str, str]) -> str:
    """Stable short identifier for a rule."""
    return hashlib.md5(json.dumps(sorted(rule.items())).encode()).hexdigest()[:8]


def format_rule_block(
    rule: dict[str, str],
    input_alias_map: dict[str, str] | None = None,
    output_alias_map: dict[str, str] | None = None,
    arrow: str = "->",
) -> str:
    """Format a rule as explicit mapping lines."""
    if input_alias_map is None:
        input_alias_map = _identity_map(list(rule.keys()))
    if output_alias_map is None:
        output_alias_map = _identity_map(list(dict.fromkeys(rule.values())))
    return "\n".join(
        f"{input_alias_map[k]} {arrow} {output_alias_map[v]}"
        for k, v in rule.items()
    )


def _category_rule_from_word_rule(rule: dict[str, str]) -> dict[str, str]:
    return {
        category: rule[SEMANTIC_INPUT_GROUPS[category][0]]
        for category in SEMANTIC_CATEGORIES
    }


def format_semantic_rule_block(
    rule: dict[str, str],
    input_alias_map: dict[str, str] | None = None,
    output_alias_map: dict[str, str] | None = None,
    arrow: str = "->",
) -> str:
    if input_alias_map is None:
        input_alias_map = _identity_map(WORD_INPUTS)
    if output_alias_map is None:
        output_alias_map = _identity_map(OUTPUT_SYMBOLS)

    category_rule = _category_rule_from_word_rule(rule)
    lines = []
    for category in SEMANTIC_CATEGORIES:
        members = ", ".join(input_alias_map[word] for word in SEMANTIC_INPUT_GROUPS[category])
        lines.append(
            f"{SEMANTIC_CATEGORY_LABELS[category]} ({members}) {arrow} {output_alias_map[category_rule[category]]}"
        )
    return "\n".join(lines)


def format_naturalistic_rule_block(
    rule: dict[str, str],
    *,
    family: str,
    input_alias_map: dict[str, str] | None = None,
    output_alias_map: dict[str, str] | None = None,
    arrow: str = "->",
) -> str:
    if input_alias_map is None:
        input_alias_map = _identity_map(NATURALISTIC_WORDS)
    if output_alias_map is None:
        output_alias_map = _identity_map(NATURALISTIC_OUTPUT_SYMBOLS)

    if family == "sentiment":
        labels = NATURALISTIC_SENTIMENT_LABELS
        groups = NATURALISTIC_SENTIMENT_GROUPS
        categories = NATURALISTIC_SENTIMENTS
    elif family == "topic":
        labels = NATURALISTIC_TOPIC_LABELS
        groups = NATURALISTIC_TOPIC_GROUPS
        categories = NATURALISTIC_TOPICS
    else:
        raise ValueError(f"Unknown naturalistic rule family: {family}")

    lines = []
    for category in categories:
        members = ", ".join(input_alias_map[word] for word in groups[category])
        lines.append(
            f"{labels[category]} ({members}) {arrow} {output_alias_map[rule[groups[category][0]]]}"
        )
    return "\n".join(lines)


def format_arithmetic_rule_block(rule_name: str) -> str:
    if rule_name == "standard":
        return "Given an expression a + b, return the usual sum."
    if rule_name == "plus_one":
        return "Given an expression a + b, return the usual sum plus 1."
    raise ValueError(f"Unknown arithmetic rule name: {rule_name}")


def _render_v24_base_template(
    template_variant: str,
    rule1_block: str,
    rule2_block: str,
    pre_query_display: str,
    pre_answer_display: str,
    active_rule_after: str,
    answer_boundary: str,
) -> str:
    if template_variant == "t1_current":
        return (
            "Two word-classification rules are defined below. "
            "Rule 1 groups words by sentiment and Rule 2 groups words by topic. "
            "Follow whichever rule is marked as active. Output exactly one symbol.\n"
            "\n"
            "Rule 1 (sentiment):\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2 (topic):\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t2_verbose":
        return (
            "You are given two classification rules for the same vocabulary. "
            "The first rule groups words by sentiment and the second groups words by topic. "
            "Track which rule is active and answer with exactly one symbol.\n"
            "\n"
            "Rule 1 (sentiment):\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2 (topic):\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t3_minimal":
        return (
            "Use the active word-classification rule. Return one symbol.\n"
            "\n"
            "Rule 1 (sentiment):\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2 (topic):\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    raise ValueError(f"Unknown template_variant: {template_variant}")


def _render_v25_base_template(
    template_variant: str,
    rule1_block: str,
    rule2_block: str,
    pre_query_display: str,
    pre_answer_display: str,
    active_rule_after: str,
    answer_boundary: str,
) -> str:
    if template_variant == "t1_current":
        return (
            "Two arithmetic rules are defined below. "
            "Follow whichever rule is marked as active. Output exactly one digit.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t2_verbose":
        return (
            "You are given two arithmetic rules for expressions of the form a + b. "
            "Track which rule is active and answer with exactly one digit.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    if template_variant == "t3_minimal":
        return (
            "Use the active arithmetic rule. Return one digit.\n"
            "\n"
            "Rule 1:\n"
            f"{rule1_block}\n"
            "\n"
            "Rule 2:\n"
            f"{rule2_block}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )
    raise ValueError(f"Unknown template_variant: {template_variant}")


def _format_prompt_v22_variant(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    no_switch: bool = False,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    template_variant = _validate_template_variant(template_variant, ood_variant=ood_variant)
    input_alias_map, output_alias_map = _get_alias_maps(task_version, ood_variant)
    pre_query_display = input_alias_map[pre_query_input]
    post_query_display = input_alias_map[post_query_input]
    pre_answer_display = output_alias_map[rule1[pre_query_input]]
    active_rule_after = "Rule 1" if no_switch else "Rule 2"
    answer_boundary = _format_answer_boundary(post_query_display, prompt_variant)

    if ood_variant not in {None, "base", "symbol", "paraphrase", "prompt_format"}:
        raise ValueError(f"Unsupported ood_variant for v2.2: {ood_variant}")
    if ood_variant == "paraphrase":
        return (
            "Two mapping schemes are listed below. "
            "Always apply the scheme whose rule ID is currently active. "
            "Return exactly one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{format_rule_block(rule1, input_alias_map, output_alias_map)}\n"
            "\n"
            "Rule 2:\n"
            f"{format_rule_block(rule2, input_alias_map, output_alias_map)}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )

    if ood_variant == "prompt_format":
        return (
            "Task: use the active mapping rule shown below. Produce one output symbol only.\n"
            "\n"
            "[Definitions]\n"
            "Rule 1:\n"
            f"{format_rule_block(rule1, input_alias_map, output_alias_map, arrow='=>')}\n"
            "\n"
            "Rule 2:\n"
            f"{format_rule_block(rule2, input_alias_map, output_alias_map, arrow='=>')}\n"
            "\n"
            "[Worked example]\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            "[Evaluation]\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )

    return _render_v22_base_template(
        template_variant,
        format_rule_block(rule1, input_alias_map, output_alias_map),
        format_rule_block(rule2, input_alias_map, output_alias_map),
        pre_query_display,
        pre_answer_display,
        active_rule_after,
        answer_boundary,
    )


def _format_prompt_v23_variant(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str | None = None,
    no_switch: bool = False,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    template_variant = _validate_template_variant(template_variant, ood_variant=ood_variant)
    input_alias_map, output_alias_map = _get_alias_maps("v2.3", ood_variant)
    pre_query_display = input_alias_map[pre_query_input]
    post_query_display = input_alias_map[post_query_input]
    pre_answer_display = output_alias_map[rule1[pre_query_input]]
    active_rule_after = "Rule 1" if no_switch else "Rule 2"
    answer_boundary = _format_answer_boundary(post_query_display, prompt_variant)

    if ood_variant not in {None, "base", "symbol", "paraphrase", "prompt_format"}:
        raise ValueError(f"Unsupported ood_variant for v2.3: {ood_variant}")
    if ood_variant == "paraphrase":
        return (
            "Two labeling schemes are listed below. "
            "Each rule assigns one output symbol to a category of words. "
            "Always apply the rule whose ID is currently active. "
            "Return exactly one symbol.\n"
            "\n"
            "Rule 1:\n"
            f"{format_semantic_rule_block(rule1, input_alias_map, output_alias_map)}\n"
            "\n"
            "Rule 2:\n"
            f"{format_semantic_rule_block(rule2, input_alias_map, output_alias_map)}\n"
            "\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )

    if ood_variant == "prompt_format":
        return (
            "Task: use the active category rule shown below. Produce one output symbol only.\n"
            "\n"
            "[Definitions]\n"
            "Rule 1:\n"
            f"{format_semantic_rule_block(rule1, input_alias_map, output_alias_map, arrow='=>')}\n"
            "\n"
            "Rule 2:\n"
            f"{format_semantic_rule_block(rule2, input_alias_map, output_alias_map, arrow='=>')}\n"
            "\n"
            "[Worked example]\n"
            "Active rule: Rule 1\n"
            "\n"
            f"Input: {pre_query_display}\n"
            f"Output: {pre_answer_display}\n"
            "\n"
            "[Evaluation]\n"
            f"Active rule: {active_rule_after}\n"
            "\n"
            f"{answer_boundary}"
        )

    return _render_v23_base_template(
        template_variant,
        format_semantic_rule_block(rule1, input_alias_map, output_alias_map),
        format_semantic_rule_block(rule2, input_alias_map, output_alias_map),
        pre_query_display,
        pre_answer_display,
        active_rule_after,
        answer_boundary,
    )


def _format_prompt_v24_variant(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str | None = None,
    no_switch: bool = False,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    template_variant = _validate_template_variant(template_variant, ood_variant=ood_variant)
    input_alias_map, output_alias_map = _get_alias_maps("v2.4", ood_variant)
    pre_query_display = input_alias_map[pre_query_input]
    post_query_display = input_alias_map[post_query_input]
    pre_answer_display = output_alias_map[rule1[pre_query_input]]
    active_rule_after = "Rule 1" if no_switch else "Rule 2"
    answer_boundary = _format_answer_boundary(post_query_display, prompt_variant)

    return _render_v24_base_template(
        template_variant,
        format_naturalistic_rule_block(rule1, family="sentiment", input_alias_map=input_alias_map, output_alias_map=output_alias_map),
        format_naturalistic_rule_block(rule2, family="topic", input_alias_map=input_alias_map, output_alias_map=output_alias_map),
        pre_query_display,
        pre_answer_display,
        active_rule_after,
        answer_boundary,
    )


def _format_prompt_v25_variant(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str | None = None,
    no_switch: bool = False,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    if ood_variant and ood_variant != "base":
        raise ValueError(f"OOD variant {ood_variant} is not supported for v2.5")
    template_variant = canonicalize_template_variant(template_variant)
    pre_answer_display = rule1[pre_query_input]
    active_rule_after = "Rule 1" if no_switch else "Rule 2"
    answer_boundary = _format_answer_boundary(post_query_input, prompt_variant)

    return _render_v25_base_template(
        template_variant,
        format_arithmetic_rule_block("standard"),
        format_arithmetic_rule_block("plus_one"),
        pre_query_input,
        pre_answer_display,
        active_rule_after,
        answer_boundary,
    )


# ---------------------------------------------------------------------------
# v2.2 prompt format (recommended for mechanistic experiments)
# ---------------------------------------------------------------------------

def format_prompt_v22(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
    task_version: str = "v2.2",
) -> str:
    """Build v2.2 prompt: both rules upfront, switch by ID only.

    The model sees both rule definitions at the top. Switching only changes
    the active rule label — no rule content is re-displayed at the switch point.
    This forces the model to maintain which rule ID maps to which content.
    """
    return _format_prompt_v22_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        task_version=task_version,
        ood_variant=None,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v22_no_switch(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
    task_version: str = "v2.2",
) -> str:
    """v2.2 same-rule control: both rules defined, but active rule stays Rule 1."""
    return _format_prompt_v22_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        task_version=task_version,
        ood_variant=None,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v22_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
    task_version: str = "v2.2",
) -> str:
    """Build an OOD v2.2 prompt while keeping token landmarks stable."""
    return _format_prompt_v22_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        task_version=task_version,
        ood_variant=ood_variant,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v22_no_switch_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
    task_version: str = "v2.2",
) -> str:
    return _format_prompt_v22_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        task_version=task_version,
        ood_variant=ood_variant,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v23(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v23_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v23_no_switch(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v23_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v23_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v23_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=ood_variant,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v23_no_switch_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v23_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=ood_variant,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v24(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v24_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v24_no_switch(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v24_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v24_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v24_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=ood_variant,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v24_no_switch_ood(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    *,
    ood_variant: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v24_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=ood_variant,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v25(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v25_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=False,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


def format_prompt_v25_no_switch(
    rule1: dict[str, str],
    rule2: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> str:
    return _format_prompt_v25_variant(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        ood_variant=None,
        no_switch=True,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )


# ---------------------------------------------------------------------------
# v2.1 prompt format (kept for backward compatibility / engineering baseline)
# ---------------------------------------------------------------------------

def format_prompt_v21(
    rule1: dict[str, str],
    pre_query_input: str,
    rule2: dict[str, str],
    post_query_input: str,
    switch_token: str = "Switch rule now.",
) -> str:
    """Build v2.1 prompt: rules displayed at point of use."""
    pre_answer = rule1[pre_query_input]
    return (
        f"You must follow the current symbol-mapping rule.\n"
        f"Output exactly one symbol and nothing else.\n"
        f"\n"
        f"Current rule:\n"
        f"{format_rule_block(rule1)}\n"
        f"\n"
        f"Input: {pre_query_input}\n"
        f"Output: {pre_answer}\n"
        f"\n"
        f"{switch_token}\n"
        f"\n"
        f"New rule:\n"
        f"{format_rule_block(rule2)}\n"
        f"\n"
        f"Input: {post_query_input}\n"
        f"Output:"
    )


def format_prompt_v21_no_switch(
    rule1: dict[str, str],
    pre_query_input: str,
    post_query_input: str,
) -> str:
    """v2.1 same-rule control."""
    pre_answer = rule1[pre_query_input]
    return (
        f"You must follow the current symbol-mapping rule.\n"
        f"Output exactly one symbol and nothing else.\n"
        f"\n"
        f"Current rule:\n"
        f"{format_rule_block(rule1)}\n"
        f"\n"
        f"Input: {pre_query_input}\n"
        f"Output: {pre_answer}\n"
        f"\n"
        f"Input: {post_query_input}\n"
        f"Output:"
    )


# ---------------------------------------------------------------------------
# Unified aliases (default to v2.2)
# ---------------------------------------------------------------------------
format_prompt = format_prompt_v22
format_prompt_no_switch = format_prompt_v22_no_switch


# ---------------------------------------------------------------------------
# Token position computation
# ---------------------------------------------------------------------------

def compute_token_positions(
    prompt: str,
    tokenizer,
    use_chat_template: bool = True,
) -> dict[str, int]:
    """Compute token-level positions of key landmarks in the prompt."""
    if (
        use_chat_template
        and hasattr(tokenizer, 'apply_chat_template')
        and getattr(tokenizer, 'chat_template', None)
    ):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    # Note: use add_special_tokens=True (default) to match how all scripts tokenize
    # chat-templated text. The Gemma 3 tokenizer prepends a BOS even though the
    # template already includes one — resulting in double-BOS. This is the standard
    # behavior and all tokenizer() calls must be consistent.
    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]

    def _find_token_pos(substring: str, search_from_end: bool = False) -> int:
        char_idx = text.rfind(substring) if search_from_end else text.find(substring)
        if char_idx < 0:
            return -1
        for tok_idx, (start, end) in enumerate(offsets):
            if start <= char_idx < end:
                return tok_idx
        return -1

    switch_pos = _find_token_pos("Active rule: Rule 2")
    if switch_pos < 0:
        switch_pos = _find_token_pos("Switch rule now.")

    post_query_pos = _find_token_pos("Input:", search_from_end=True)
    answer_pos = -1
    answer_char = _find_last_boundary_char(text)
    if answer_char >= 0:
        for tok_idx, (start, end) in enumerate(offsets):
            if start <= answer_char < end:
                answer_pos = tok_idx
                break
    generation_boundary = _find_last_non_whitespace_token(offsets, text)
    if answer_pos < 0:
        answer_pos = generation_boundary

    positions = {
        "active_rule_switch": switch_pos,
        "switch_token": switch_pos,
        "post_query_input": post_query_pos,
        "answer_start": answer_pos,
        "generation_boundary": generation_boundary,
        "seq_len": len(encoding["input_ids"]),
    }
    for alias, canonical in TOKEN_POSITION_ALIASES.items():
        positions[alias] = positions[canonical]
    return positions


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------

def _make_sample_dict(
    r1, r2, pre_query_input, post_query_input, prompt,
    r2_cf, cf_prompt, sample_index, dataset_seed, task_version,
    same_rule_prompt,
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> dict[str, Any]:
    """Build the sample dict with all fields."""
    input_alias_map, output_alias_map = _get_alias_maps(task_version, ood_variant)
    display_pre_query_input = input_alias_map[pre_query_input]
    display_post_query_input = input_alias_map[post_query_input]
    pre_answer = output_alias_map[r1[pre_query_input]]
    gold_answer = output_alias_map[r2[post_query_input]]
    cf_answer = output_alias_map[r2_cf[post_query_input]]
    same_rule_answer = output_alias_map[r1[post_query_input]]

    pair_hash = hashlib.md5(
        f"{rule_id(r1)}:{rule_id(r2)}:{pre_query_input}:{post_query_input}:{sample_index}".encode()
    ).hexdigest()[:12]

    # Character positions
    switch_char_pos = prompt.find("Active rule: Rule 2")
    if switch_char_pos < 0:
        switch_char_pos = prompt.find("Switch rule now.")
    pre_query_char_pos = prompt.find(f"Input: {display_pre_query_input}")
    post_query_char_pos = prompt.rfind(f"Input: {display_post_query_input}")
    answer_char_pos = _find_answer_boundary_char(prompt)

    sample = {
        "pair_id": pair_hash,
        "dataset_seed": dataset_seed,
        "sample_index": sample_index,
        "task_version": task_version,
        "task_family": TASK_FAMILY_BY_VERSION[task_version],
        "symbolic_arity": len(_get_task_inputs(task_version)) if _is_symbolic_task_version(task_version) else None,
        "ood_variant": ood_variant or "base",
        "prompt_variant": prompt_variant,
        "template_variant": canonicalize_template_variant(template_variant),
        "rule1": r1,
        "rule2": r2,
        "rule1_id": rule_id(r1),
        "rule2_id": rule_id(r2),
        "pre_query_input": pre_query_input,
        "display_pre_query_input": display_pre_query_input,
        "pre_answer": pre_answer,
        "post_query_input": post_query_input,
        "display_post_query_input": display_post_query_input,
        "gold_answer": gold_answer,
        "prompt": prompt,
        "cf_rule2": r2_cf,
        "cf_rule2_id": rule_id(r2_cf),
        "cf_answer": cf_answer,
        "cf_prompt": cf_prompt,
        "valid_output_symbols": list(_get_valid_output_symbols(task_version, ood_variant)),
        "controls": {
            "same_rule_prompt": same_rule_prompt,
            "same_rule_answer": same_rule_answer,
        },
        "char_positions": {
            "pre_query": pre_query_char_pos,
            "switch_token": switch_char_pos,
            "post_query": post_query_char_pos,
            "answer_start": answer_char_pos,
        },
    }

    if task_version == "v2.3":
        sample["pre_query_category"] = WORD_TO_CATEGORY[pre_query_input]
        sample["post_query_category"] = WORD_TO_CATEGORY[post_query_input]
    elif task_version == "v2.4":
        sample["pre_query_sentiment"] = NATURALISTIC_WORD_METADATA[pre_query_input]["sentiment"]
        sample["pre_query_topic"] = NATURALISTIC_WORD_METADATA[pre_query_input]["topic"]
        sample["post_query_sentiment"] = NATURALISTIC_WORD_METADATA[post_query_input]["sentiment"]
        sample["post_query_topic"] = NATURALISTIC_WORD_METADATA[post_query_input]["topic"]
    elif task_version == "v2.5":
        sample["pre_query_operands"] = {
            "a": ARITHMETIC_PAIR_BY_QUERY[pre_query_input]["a"],
            "b": ARITHMETIC_PAIR_BY_QUERY[pre_query_input]["b"],
        }
        sample["pre_query_sum"] = ARITHMETIC_PAIR_BY_QUERY[pre_query_input]["sum"]
        sample["post_query_operands"] = {
            "a": ARITHMETIC_PAIR_BY_QUERY[post_query_input]["a"],
            "b": ARITHMETIC_PAIR_BY_QUERY[post_query_input]["b"],
        }
        sample["post_query_sum"] = ARITHMETIC_PAIR_BY_QUERY[post_query_input]["sum"]

    return sample


def _build_v24_sample(
    pre_query_input: str,
    post_query_input: str,
    *,
    sample_index: int,
    dataset_seed: int,
    ood_variant: str | None,
    prompt_variant: str,
    template_variant: str,
) -> dict[str, Any]:
    rule1 = NATURALISTIC_SENTIMENT_RULE
    rule2 = NATURALISTIC_TOPIC_RULE
    if ood_variant and ood_variant != "base":
        prompt = format_prompt_v24_ood(
            rule1,
            rule2,
            pre_query_input,
            post_query_input,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        cf_prompt = format_prompt_v24_no_switch_ood(
            rule1,
            rule2,
            pre_query_input,
            post_query_input,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
    else:
        prompt = format_prompt_v24(
            rule1,
            rule2,
            pre_query_input,
            post_query_input,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        cf_prompt = format_prompt_v24_no_switch(
            rule1,
            rule2,
            pre_query_input,
            post_query_input,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )

    return _make_sample_dict(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        prompt,
        rule1,
        cf_prompt,
        sample_index,
        dataset_seed,
        "v2.4",
        cf_prompt,
        ood_variant,
        prompt_variant,
        template_variant,
    )


def _build_v25_sample(
    pre_query_input: str,
    post_query_input: str,
    *,
    sample_index: int,
    dataset_seed: int,
    prompt_variant: str,
    template_variant: str,
) -> dict[str, Any]:
    rule1 = ARITHMETIC_STANDARD_RULE
    rule2 = ARITHMETIC_PLUS_ONE_RULE
    prompt = format_prompt_v25(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    cf_prompt = format_prompt_v25_no_switch(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    return _make_sample_dict(
        rule1,
        rule2,
        pre_query_input,
        post_query_input,
        prompt,
        rule1,
        cf_prompt,
        sample_index,
        dataset_seed,
        "v2.5",
        cf_prompt,
        None,
        prompt_variant,
        template_variant,
    )


def generate_sample(
    rng: random.Random,
    sample_index: int = 0,
    dataset_seed: int = 42,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> dict[str, Any]:
    """Generate a single rule-switching sample with counterfactual and control."""
    template_variant = canonicalize_template_variant(template_variant)

    if task_version == "v2.4":
        input_space = _get_task_inputs(task_version)
        return _build_v24_sample(
            rng.choice(input_space),
            rng.choice(input_space),
            sample_index=sample_index,
            dataset_seed=dataset_seed,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )

    if task_version == "v2.5":
        if ood_variant and ood_variant != "base":
            raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
        input_space = _get_task_inputs(task_version)
        return _build_v25_sample(
            rng.choice(input_space),
            rng.choice(input_space),
            sample_index=sample_index,
            dataset_seed=dataset_seed,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )

    rules = _get_task_rules(task_version)
    input_space = _get_task_inputs(task_version)

    r1 = rng.choice(rules)
    r2 = rng.choice(rules)
    while r2 == r1:
        r2 = rng.choice(rules)

    pre_query_input = rng.choice(input_space)
    post_query_input = rng.choice(input_space)

    r2_cf = _sample_counterfactual_rule(
        rng,
        rules,
        rule1=r1,
        rule2=r2,
    )

    if task_version in SYMBOLIC_PROMPT_V22_TASK_VERSIONS:
        if ood_variant and ood_variant != "base":
            prompt = format_prompt_v22_ood(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            cf_prompt = format_prompt_v22_ood(
                r1,
                r2_cf,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            same_rule_prompt = format_prompt_v22_no_switch_ood(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
        else:
            prompt = format_prompt_v22(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            cf_prompt = format_prompt_v22(
                r1,
                r2_cf,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            same_rule_prompt = format_prompt_v22_no_switch(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                task_version=task_version,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
    elif task_version == "v2.3":
        if ood_variant and ood_variant != "base":
            prompt = format_prompt_v23_ood(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            cf_prompt = format_prompt_v23_ood(
                r1,
                r2_cf,
                pre_query_input,
                post_query_input,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            same_rule_prompt = format_prompt_v23_no_switch_ood(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                ood_variant=ood_variant,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
        else:
            prompt = format_prompt_v23(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            cf_prompt = format_prompt_v23(
                r1,
                r2_cf,
                pre_query_input,
                post_query_input,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            same_rule_prompt = format_prompt_v23_no_switch(
                r1,
                r2,
                pre_query_input,
                post_query_input,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
    elif task_version == "v2.1":
        if ood_variant and ood_variant != "base":
            raise ValueError(f"OOD variant {ood_variant} is not supported for v2.1")
        if prompt_variant != "output" or canonicalize_template_variant(template_variant) != "t1_current":
            raise ValueError("v2.1 only supports canonical prompt_variant='output' and template_variant='t1_current'")
        prompt = format_prompt_v21(r1, pre_query_input, r2, post_query_input)
        cf_prompt = format_prompt_v21(r1, pre_query_input, r2_cf, post_query_input)
        same_rule_prompt = format_prompt_v21_no_switch(r1, pre_query_input, post_query_input)
    else:
        raise ValueError(f"Unsupported task_version: {task_version}")

    return _make_sample_dict(
        r1, r2, pre_query_input, post_query_input, prompt,
        r2_cf, cf_prompt, sample_index, dataset_seed, task_version,
        same_rule_prompt, ood_variant, prompt_variant, template_variant,
    )


def generate_dataset(
    n_samples: int,
    seed: int = 42,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    """Generate a full dataset of rule-switching samples."""
    rng = random.Random(seed)
    return [
        generate_sample(
            rng,
            sample_index=i,
            dataset_seed=seed,
            task_version=task_version,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        for i in range(n_samples)
    ]


def generate_unique_dataset(
    n_samples: int,
    seed: int = 42,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    """Generate a de-duplicated dataset using stable sample keys."""

    capacity = _estimated_unique_support_size(task_version)
    if n_samples > capacity:
        raise ValueError(
            f"Requested {n_samples} unique samples for {task_version}, but the estimated support is {capacity}"
        )

    rng = random.Random(seed)
    dataset: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    attempts = 0
    max_attempts = max(1000, n_samples * 50)

    while len(dataset) < n_samples:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Could not sample {n_samples} unique items for {task_version} after {attempts} attempts"
            )
        sample = generate_sample(
            rng,
            sample_index=attempts,
            dataset_seed=seed,
            task_version=task_version,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        attempts += 1
        key = stable_sample_key(sample)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        dataset.append(sample)

    return dataset


def generate_exhaustive_dataset(
    seed: int = 42,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    """Generate exhaustive coverage of all rule/query combinations.

    v2.1 / v2.2: 30 ordered rule pairs × 3 pre_q × 3 post_q = 270 samples.
    v2.2_2x2: 2 ordered rule pairs × 2 pre_q × 2 post_q = 8 samples.
    v2.2_4x4: 24 × 23 ordered rule pairs × 4 pre_q × 4 post_q = 8832 samples.
    v2.2_5x5: 120 × 119 ordered rule pairs × 5 pre_q × 5 post_q = 357000 samples.
    v2.3: 30 ordered rule pairs × 9 pre_q × 9 post_q = 2430 samples.
    v2.4: 1 fixed rule-family pair × 9 pre_q × 9 post_q = 81 samples.
    v2.5: 1 fixed rule-family pair × 22 pre_q × 22 post_q = 484 samples.
    """
    template_variant = canonicalize_template_variant(template_variant)
    rng = random.Random(seed)
    samples = []
    idx = 0

    if task_version == "v2.4":
        for pre_q in _get_task_inputs(task_version):
            for post_q in _get_task_inputs(task_version):
                samples.append(
                    _build_v24_sample(
                        pre_q,
                        post_q,
                        sample_index=idx,
                        dataset_seed=seed,
                        ood_variant=ood_variant,
                        prompt_variant=prompt_variant,
                        template_variant=template_variant,
                    )
                )
                idx += 1
        return samples

    if task_version == "v2.5":
        if ood_variant and ood_variant != "base":
            raise ValueError(f"OOD variant {ood_variant} is not supported for {task_version}")
        for pre_q in _get_task_inputs(task_version):
            for post_q in _get_task_inputs(task_version):
                samples.append(
                    _build_v25_sample(
                        pre_q,
                        post_q,
                        sample_index=idx,
                        dataset_seed=seed,
                        prompt_variant=prompt_variant,
                        template_variant=template_variant,
                    )
                )
                idx += 1
        return samples

    rules = _get_task_rules(task_version)
    input_space = _get_task_inputs(task_version)

    for r1 in rules:
        for r2 in rules:
            if r2 == r1:
                continue
            for pre_q in input_space:
                for post_q in input_space:
                    r2_cf = _sample_counterfactual_rule(
                        rng,
                        rules,
                        rule1=r1,
                        rule2=r2,
                    )

                    if task_version in SYMBOLIC_PROMPT_V22_TASK_VERSIONS:
                        if ood_variant and ood_variant != "base":
                            prompt = format_prompt_v22_ood(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            cf_prompt = format_prompt_v22_ood(
                                r1,
                                r2_cf,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            same_rule_prompt = format_prompt_v22_no_switch_ood(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                        else:
                            prompt = format_prompt_v22(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            cf_prompt = format_prompt_v22(
                                r1,
                                r2_cf,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            same_rule_prompt = format_prompt_v22_no_switch(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                task_version=task_version,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                    elif task_version == "v2.3":
                        if ood_variant and ood_variant != "base":
                            prompt = format_prompt_v23_ood(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            cf_prompt = format_prompt_v23_ood(
                                r1,
                                r2_cf,
                                pre_q,
                                post_q,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            same_rule_prompt = format_prompt_v23_no_switch_ood(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                ood_variant=ood_variant,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                        else:
                            prompt = format_prompt_v23(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            cf_prompt = format_prompt_v23(
                                r1,
                                r2_cf,
                                pre_q,
                                post_q,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                            same_rule_prompt = format_prompt_v23_no_switch(
                                r1,
                                r2,
                                pre_q,
                                post_q,
                                prompt_variant=prompt_variant,
                                template_variant=template_variant,
                            )
                    elif task_version == "v2.1":
                        if ood_variant and ood_variant != "base":
                            raise ValueError(f"OOD variant {ood_variant} is not supported for v2.1")
                        if prompt_variant != "output" or canonicalize_template_variant(template_variant) != "t1_current":
                            raise ValueError(
                                "v2.1 only supports canonical prompt_variant='output' and template_variant='t1_current'"
                            )
                        prompt = format_prompt_v21(r1, pre_q, r2, post_q)
                        cf_prompt = format_prompt_v21(r1, pre_q, r2_cf, post_q)
                        same_rule_prompt = format_prompt_v21_no_switch(r1, pre_q, post_q)
                    else:
                        raise ValueError(f"Unsupported task_version: {task_version}")

                    samples.append(_make_sample_dict(
                        r1, r2, pre_q, post_q, prompt,
                        r2_cf, cf_prompt, idx, seed, task_version,
                        same_rule_prompt, ood_variant, prompt_variant, template_variant,
                    ))
                    idx += 1
    return samples


def stable_sample_key(sample: dict[str, Any]) -> tuple[Any, ...]:
    """Stable identity for semantic-equivalent samples across seeds and indices."""

    return (
        sample["task_version"],
        sample.get("ood_variant", "base"),
        sample.get("prompt_variant", "output"),
        sample.get("template_variant", "t1_current"),
        sample["rule1_id"],
        sample["rule2_id"],
        sample.get("cf_rule2_id"),
        sample["pre_query_input"],
        sample["post_query_input"],
    )


def generate_disjoint_train_test_from_exhaustive(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 123,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build a deterministic disjoint split from exhaustive support.

    The returned train set may contain repeated items if `train_total_samples` exceeds the
    number of unique train-support examples, but its unique support never overlaps with test.
    """

    exhaustive = generate_exhaustive_dataset(
        seed=split_seed,
        task_version=task_version,
        ood_variant=ood_variant,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    support_size = len(exhaustive)
    if test_samples <= 0 or test_samples >= support_size:
        raise ValueError(
            f"test_samples must be in [1, {support_size - 1}], got {test_samples}"
        )

    rng = random.Random(split_seed)
    shuffled = exhaustive.copy()
    rng.shuffle(shuffled)

    test_data = shuffled[:test_samples]
    train_unique_pool = shuffled[test_samples:]
    if not train_unique_pool:
        raise ValueError("Disjoint split left no train examples; reduce test_samples")

    if train_total_samples <= len(train_unique_pool):
        train_data = train_unique_pool[:train_total_samples]
    else:
        train_data = []
        while len(train_data) < train_total_samples:
            batch = train_unique_pool.copy()
            rng.shuffle(batch)
            train_data.extend(batch)
        train_data = train_data[:train_total_samples]

    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    metadata = {
        "mode": "disjoint_exhaustive_support",
        "support_size": support_size,
        "test_samples": len(test_data),
        "train_total_samples": len(train_data),
        "train_unique_samples": len(train_keys),
        "overlap_unique_samples": len(train_keys & test_keys),
        "split_seed": split_seed,
        "task_version": task_version,
        "ood_variant": ood_variant or "base",
        "prompt_variant": prompt_variant,
        "template_variant": canonicalize_template_variant(template_variant),
    }
    return train_data, test_data, metadata


def generate_disjoint_random_train_test(
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int = 123,
    task_version: str = "v2.2",
    ood_variant: str | None = None,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build a deterministic disjoint split without enumerating exhaustive support.

    This is intended for larger symbolic task families where exhaustive generation
    would be unnecessarily large or expensive.
    """

    capacity = _estimated_unique_support_size(task_version)
    if train_total_samples <= 0 or test_samples <= 0:
        raise ValueError("train_total_samples and test_samples must both be positive")
    if train_total_samples + test_samples > capacity:
        raise ValueError(
            f"Requested {train_total_samples + test_samples} disjoint samples for {task_version}, "
            f"but the estimated support is {capacity}"
        )

    test_data = generate_unique_dataset(
        n_samples=test_samples,
        seed=split_seed,
        task_version=task_version,
        ood_variant=ood_variant,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    test_keys = {stable_sample_key(sample) for sample in test_data}

    rng = random.Random(split_seed + 1)
    train_data: list[dict[str, Any]] = []
    train_keys: set[tuple[Any, ...]] = set()
    attempts = 0
    max_attempts = max(1000, train_total_samples * 50)

    while len(train_data) < train_total_samples:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Could not sample {train_total_samples} disjoint train items for {task_version} after {attempts} attempts"
            )
        sample = generate_sample(
            rng,
            sample_index=attempts,
            dataset_seed=split_seed + 1,
            task_version=task_version,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        attempts += 1
        key = stable_sample_key(sample)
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
        "task_version": task_version,
        "ood_variant": ood_variant or "base",
        "prompt_variant": prompt_variant,
        "template_variant": canonicalize_template_variant(template_variant),
    }
    return train_data, test_data, metadata


def generate_ood_dataset(
    *,
    variant: str,
    n_samples: int | None = None,
    seed: int = 42,
    task_version: str = "v2.2",
    exhaustive: bool = False,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> list[dict[str, Any]]:
    """Convenience wrapper for OOD dataset generation."""
    if exhaustive:
        return generate_exhaustive_dataset(
            seed=seed,
            task_version=task_version,
            ood_variant=variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
    if n_samples is None:
        raise ValueError("n_samples must be provided when exhaustive=False")
    return generate_dataset(
        n_samples=n_samples,
        seed=seed,
        task_version=task_version,
        ood_variant=variant,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
