"""Interface Invariance Extension: 12-variant prompt robustness study.

Tests whether the readout-causality dissociation survives diverse prompt
structural changes beyond answer-boundary format. Covers:
  - 5 existing answer-boundary variants (output, answer, result, direct_next_line, blank_line)
  - 3 switch-marker variants (natural-language, special-token, blank-separator)
  - 2 definition-position variants (back-loaded, interleaved-with-demos)
  - 1 query-distance variant (+10 filler sentences)
  - 1 multi-switch variant (R1→R2→R1 double switch)

Runs on Gemma 4B (boundary L23), Gemma 12B (boundary L29), and optional
Qwen2.5-3B mini-sweeps (boundary L32).
"""

from __future__ import annotations

import argparse
import copy
import gc
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ── repo path setup ──────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from supplement_experiment_utils import (
    DEFAULT_SEEDS,
    add_wilson,
    aggregate_seed_metrics,
    compute_saturation_rank,
    get_git_commit,
    parse_int_list,
    prepare_output_dir,
    save_json,
    strip_sample_records,
)
from src.datasets.ruleswitch.evaluate import evaluate_batch, parse_answer
from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    format_rule_block,
    generate_disjoint_random_train_test,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.model_configs import load_model_from_config
from src.runtime import configure_hf_environment

configure_hf_environment()

# ── constants ────────────────────────────────────────────────────────────
OUTPUT_ROOT = "runs/interface_invariance"

# Original 5 answer-boundary variants use the generator directly
ANSWER_BOUNDARY_VARIANTS = ["output", "answer", "result", "direct_next_line", "blank_line"]

# 7 new structural variants that require prompt rewriting
STRUCTURAL_VARIANTS = [
    "switch_natural",       # "Now use Rule 2:" instead of "Active rule: Rule 2"
    "switch_special",       # "<SWITCH>" token marker
    "switch_blank_sep",     # blank line only (no explicit switch marker)
    "def_back_loaded",      # definitions moved after the demo
    "def_interleaved",      # R1 def → demo → R2 def → switch → query
    "filler_padded",        # +10 filler sentences between defs and query
    "multi_switch",         # R1→R2→R1 (double switch, final = R1)
]

ALL_VARIANTS = ANSWER_BOUNDARY_VARIANTS + STRUCTURAL_VARIANTS

FILLER_SENTENCES = [
    "The following information is provided for context only.",
    "Please continue to follow the instructions given above.",
    "This paragraph serves as a spacing element in the prompt.",
    "No additional rules are being introduced in this section.",
    "The mapping definitions remain exactly as stated earlier.",
    "You should ignore this filler text when computing your answer.",
    "These sentences exist solely to increase the distance between sections.",
    "Continue applying whichever rule is marked as active.",
    "The symbols and their mappings have not changed.",
    "Proceed to the query below and produce your answer.",
]

MODEL_SPECS = {
    "gemma3_4b_it": {
        "config": "gemma3_4b_it",
        "boundary_layer": 23,
        "target_rank": 2,
        "probe_layers": [0, 5, 9, 14, 17, 20, 21, 22, 23, 24, 26, 29, 33],
        "boundary_scan": [0, 8, 16, 20, 22, 23, 24, 26, 29, 33],
    },
    "gemma3_12b_it": {
        "config": "gemma3_12b_it",
        "boundary_layer": 29,
        "target_rank": 7,
        "probe_layers": [0, 9, 17, 20, 24, 27, 28, 29, 32, 36, 40, 47],
        "boundary_scan": [0, 8, 16, 20, 24, 27, 28, 29, 32, 36, 47],
    },
    "qwen25_3b_instruct": {
        "config": "qwen25_3b_instruct",
        "boundary_layer": 32,
        "target_rank": 4,
        "probe_layers": [0, 8, 16, 20, 24, 28, 31, 32, 35],
        "boundary_scan": [0, 8, 16, 20, 24, 28, 31, 32, 35],
    },
}


# ── structural variant prompt builders ───────────────────────────────────

def _rewrite_switch_marker(prompt: str, style: str) -> str:
    """Replace 'Active rule: Rule 2' with an alternative switch marker."""
    if style == "natural":
        return prompt.replace("Active rule: Rule 2", "Now use Rule 2:")
    if style == "special":
        return prompt.replace("Active rule: Rule 2", "<SWITCH>\nRule 2")
    if style == "blank_sep":
        # Remove the explicit switch marker, leave just a blank line
        return prompt.replace("Active rule: Rule 2\n", "\n")
    raise ValueError(f"Unknown switch marker style: {style}")


def _rewrite_cf_switch_marker(prompt: str, style: str) -> str:
    """Same rewrite logic applied to cf_prompt (which uses a different Rule 2)."""
    # cf_prompt also uses "Active rule: Rule 2" for the switch
    return _rewrite_switch_marker(prompt, style)


def _build_back_loaded_prompt(sample: dict[str, Any]) -> str:
    """Move rule definitions to after the demo, just before the query."""
    r1 = sample["rule1"]
    r2 = sample["rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2)}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_back_loaded_cf_prompt(sample: dict[str, Any]) -> str:
    """Back-loaded variant for cf_prompt."""
    r1 = sample["rule1"]
    r2_cf = sample["cf_rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2_cf)}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_interleaved_prompt(sample: dict[str, Any]) -> str:
    """Rule 1 def → demo → Rule 2 def → switch → query."""
    r1 = sample["rule1"]
    r2 = sample["rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2)}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_interleaved_cf_prompt(sample: dict[str, Any]) -> str:
    """Interleaved variant for cf_prompt."""
    r1 = sample["rule1"]
    r2_cf = sample["cf_rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2_cf)}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_filler_padded_prompt(sample: dict[str, Any]) -> str:
    """Canonical structure with +10 filler sentences between defs and query."""
    r1 = sample["rule1"]
    r2 = sample["rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    filler_block = "\n".join(FILLER_SENTENCES)
    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2)}\n"
        "\n"
        f"{filler_block}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        f"{filler_block}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_filler_padded_cf_prompt(sample: dict[str, Any]) -> str:
    """Filler-padded variant for cf_prompt."""
    r1 = sample["rule1"]
    r2_cf = sample["cf_rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    filler_block = "\n".join(FILLER_SENTENCES)
    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2_cf)}\n"
        "\n"
        f"{filler_block}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        f"{filler_block}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_multi_switch_prompt(sample: dict[str, Any]) -> str:
    """R1→R2→R1 double switch. Final active rule is Rule 1, so gold=R1 answer."""
    r1 = sample["rule1"]
    r2 = sample["rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def _build_multi_switch_cf_prompt(sample: dict[str, Any]) -> str:
    """Multi-switch cf: R1→R2_cf→R1. Final rule is R1 (same as base multi-switch)."""
    r1 = sample["rule1"]
    r2_cf = sample["cf_rule2"]
    pre_q = sample["display_pre_query_input"]
    post_q = sample["display_post_query_input"]
    pre_ans = sample["pre_answer"]

    return (
        "Two symbol-mapping rules are defined below. "
        "Follow whichever rule is marked as active. "
        "Output exactly one symbol.\n"
        "\n"
        "Rule 1:\n"
        f"{format_rule_block(r1)}\n"
        "\n"
        "Rule 2:\n"
        f"{format_rule_block(r2_cf)}\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {pre_q}\n"
        f"Output: {pre_ans}\n"
        "\n"
        "Active rule: Rule 2\n"
        "\n"
        "Active rule: Rule 1\n"
        "\n"
        f"Input: {post_q}\n"
        "Output:"
    )


def apply_structural_variant(
    samples: list[dict[str, Any]],
    variant: str,
) -> list[dict[str, Any]]:
    """Rewrite prompt/cf_prompt/gold_answer/cf_answer for a structural variant.

    Returns a deep copy with modified prompts. For multi_switch, the gold/cf
    answers are swapped since the final rule is R1 (not R2).
    """
    out = []
    for sample in samples:
        s = copy.deepcopy(sample)

        if variant in ("switch_natural", "switch_special", "switch_blank_sep"):
            style = variant.replace("switch_", "")
            s["prompt"] = _rewrite_switch_marker(s["prompt"], style)
            s["cf_prompt"] = _rewrite_cf_switch_marker(s["cf_prompt"], style)

        elif variant == "def_back_loaded":
            s["prompt"] = _build_back_loaded_prompt(s)
            s["cf_prompt"] = _build_back_loaded_cf_prompt(s)

        elif variant == "def_interleaved":
            s["prompt"] = _build_interleaved_prompt(s)
            s["cf_prompt"] = _build_interleaved_cf_prompt(s)

        elif variant == "filler_padded":
            s["prompt"] = _build_filler_padded_prompt(s)
            s["cf_prompt"] = _build_filler_padded_cf_prompt(s)

        elif variant == "multi_switch":
            s["prompt"] = _build_multi_switch_prompt(s)
            s["cf_prompt"] = _build_multi_switch_cf_prompt(s)
            # Multi-switch: R1→R2→R1 — final rule is R1
            # gold_answer = R1[post_query], cf_answer should differ
            # The "counterfactual" for multi-switch: base uses R1→R2→R1 (final=R1),
            # cf uses R1→R2_cf→R1 (final=R1). Both end on R1, so we need the
            # cf to be a version where the FINAL rule is different.
            # Actually for multi-switch, the meaningful comparison is:
            # base prompt (final=R1, gold=R1[post_q]) vs
            # cf prompt where we substitute a different R1:
            # But that changes the experimental design fundamentally.
            #
            # Simpler approach: keep R1→R2→R1 vs R1→R2→R2 (cf omits second switch-back)
            # Then: base final=R1, cf final=R2 → gold=R1[post_q], cf=R2[post_q]
            # This is the standard counterfactual comparison.
            s["prompt"] = _build_multi_switch_prompt(s)
            # For cf: R1→R2 only (no switch back), same as canonical
            # Just use the canonical cf_prompt structure
            s["cf_prompt"] = (
                "Two symbol-mapping rules are defined below. "
                "Follow whichever rule is marked as active. "
                "Output exactly one symbol.\n"
                "\n"
                "Rule 1:\n"
                f"{format_rule_block(s['rule1'])}\n"
                "\n"
                "Rule 2:\n"
                f"{format_rule_block(s['cf_rule2'])}\n"
                "\n"
                "Active rule: Rule 1\n"
                "\n"
                f"Input: {s['display_pre_query_input']}\n"
                f"Output: {s['pre_answer']}\n"
                "\n"
                "Active rule: Rule 2\n"
                "\n"
                "Active rule: Rule 1\n"
                "\n"
                f"Input: {s['display_post_query_input']}\n"
                "Output:"
            )
            # Gold answer under R1 for base, cf answer under R1 with different R2 context
            # Actually for proper patching: we patch base→cf residual
            # base: final rule R1, gold = R1[post_q]
            # cf: final rule R1 too but with different R2 defined
            # The flip means: output changes from R1[post_q] to something else
            # This tests whether the model's internal state is affected by
            # the content of the intermediate R2, even though final rule is R1
            # Keep gold/cf answers as-is from the original sample:
            # gold = R2[post_q], cf = R2_cf[post_q] — these are from the single-switch version
            # For multi-switch, we redefine:
            # gold = R1[post_q] (since final rule is R1)
            s["gold_answer"] = s["controls"]["same_rule_answer"]  # R1[post_q]
            # cf_answer = R2[post_q] (what we'd get with single-switch)
            s["cf_answer"] = sample["gold_answer"]  # original R2[post_q]
        else:
            raise ValueError(f"Unknown structural variant: {variant}")

        out.append(s)
    return out


# ── probe training ───────────────────────────────────────────────────────

def train_probe(
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
) -> float:
    """Train L1-logistic probe and return test accuracy."""
    X_train = np.concatenate([train_base, train_cf], axis=0)
    y_train = np.concatenate([train_labels, 1 - train_labels], axis=0)
    X_test = np.concatenate([test_base, test_cf], axis=0)
    y_test = np.concatenate([test_labels, 1 - test_labels], axis=0)

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=5000),
    )
    pipe.fit(X_train, y_train)
    return float(pipe.score(X_test, y_test))


# ── main experiment ──────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interface invariance extension (12 variants)")
    p.add_argument("--models", default="gemma3_4b_it,gemma3_12b_it",
                    help="Comma-separated model config names")
    p.add_argument("--seed-list", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--train-pool", type=int, default=990)
    p.add_argument("--test-samples", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--bootstrap-samples", type=int, default=5000)
    p.add_argument("--output-root", default=OUTPUT_ROOT)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--variants", default=None,
                    help="Comma-separated subset of variants to run (default: all 12)")
    return p.parse_args()


def _apply_smoke(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_pool = 128
    args.test_samples = 24
    args.batch_size = 2
    args.bootstrap_samples = 500


def _find_boundary(layer_flips: dict[int, float], threshold_frac: float = 0.75) -> int | None:
    """Find earliest layer with flip >= threshold_frac * best."""
    if not layer_flips:
        return None
    best = max(layer_flips.values())
    if best < 0.01:
        return None
    threshold = threshold_frac * best
    for layer in sorted(layer_flips):
        if layer_flips[layer] >= threshold:
            return layer
    return None


def main() -> None:
    args = parse_args()
    _apply_smoke(args)

    output_dir = prepare_output_dir(output_root=args.output_root, output_dir=args.output_dir)
    save_json(output_dir / "args.json", vars(args))

    seeds = parse_int_list(args.seed_list)
    model_names = [m.strip() for m in args.models.split(",")]
    variants = [v.strip() for v in args.variants.split(",")] if args.variants else ALL_VARIANTS

    print(f"[interface_invariance] variants={variants}, models={model_names}, seeds={seeds}")
    print(f"[interface_invariance] output_dir={output_dir}")

    all_rows: list[dict[str, Any]] = []

    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        print(f"\n{'='*60}")
        print(f"[{model_name}] Loading model...")

        model, tokenizer, model_config = load_model_from_config(spec["config"])
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        boundary_layer = spec["boundary_layer"]
        target_rank = spec["target_rank"]
        boundary_scan = spec["boundary_scan"]
        b_minus_2 = boundary_layer - 2

        for variant in variants:
            print(f"\n  --- Variant: {variant} ---")
            variant_dir = model_dir / variant
            variant_dir.mkdir(parents=True, exist_ok=True)

            seed_wr_metrics: dict[int, dict] = {}
            seed_rank_metrics: dict[int, dict] = {}
            seed_boundaries: list[int | None] = []
            seed_probe_accs: list[float] = []
            seed_rows: list[dict] = []

            for seed in seeds:
                print(f"    seed={seed}")
                seed_dir = variant_dir / f"seed_{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)

                # ── generate data ────────────────────────────────────
                is_structural = variant in STRUCTURAL_VARIANTS
                gen_prompt_variant = "output" if is_structural else variant

                train_pool, test_data, split_meta = generate_disjoint_random_train_test(
                    train_total_samples=args.train_pool,
                    test_samples=args.test_samples,
                    split_seed=seed,
                    task_version="v2.2",
                    prompt_variant=gen_prompt_variant,
                    template_variant="t1_current",
                )

                if is_structural:
                    test_data = apply_structural_variant(test_data, variant)
                    train_pool = apply_structural_variant(train_pool, variant)

                # ── baseline ─────────────────────────────────────────
                base_outputs = generate_baseline_outputs(
                    model, tokenizer, test_data, batch_size=args.batch_size,
                )
                cf_outputs = generate_baseline_outputs(
                    model, tokenizer, test_data, prompt_key="cf_prompt",
                    batch_size=args.batch_size,
                )
                base_eval = evaluate_batch(
                    base_outputs, [s["gold_answer"] for s in test_data],
                )
                cf_eval = evaluate_batch(
                    cf_outputs, [s["cf_answer"] for s in test_data],
                )
                gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
                gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

                print(f"      baseline: base_EM={base_eval['exact_match']:.3f}, "
                      f"cf_EM={cf_eval['exact_match']:.3f}")

                # ── WR patching: scan layers to find boundary ────────
                layer_flips: dict[int, float] = {}
                layer_metrics: dict[int, dict] = {}

                for layer_idx in boundary_scan:
                    cf_seqs = cache_sequence_activations(
                        model, tokenizer, test_data,
                        layer_idx=layer_idx, hook_point="resid_post",
                        prompt_key="cf_prompt",
                        desc=f"{variant} s{seed} WR L{layer_idx}",
                    )
                    met = run_answer_onset_window_patching(
                        model, tokenizer, test_data,
                        layer_idx=layer_idx, hook_point="resid_post",
                        source_sequences=cf_seqs,
                        source_prompt_key="cf_prompt",
                        baseline_outputs=base_outputs,
                        gold_base_ids=gold_base_ids,
                        gold_cf_ids=gold_cf_ids,
                        parse_fn=parse_answer,
                        token_position_fn=compute_token_positions,
                        return_records=True,
                    )
                    met = add_wilson(met)
                    layer_flips[layer_idx] = float(met["flip_to_cf_rate"])
                    layer_metrics[layer_idx] = met
                    del cf_seqs
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                detected_boundary = _find_boundary(layer_flips)
                best_layer = max(layer_flips, key=lambda l: layer_flips[l]) if layer_flips else None
                wr_at_boundary = layer_flips.get(boundary_layer, 0.0)

                # Use detected boundary for rank test, fallback to known boundary
                rank_layer = detected_boundary if detected_boundary else boundary_layer

                print(f"      WR@L{boundary_layer}={wr_at_boundary:.3f}, "
                      f"detected_boundary=L{detected_boundary}, "
                      f"best_layer=L{best_layer}={layer_flips.get(best_layer, 0):.3f}")

                # ── rank-k patching at boundary ──────────────────────
                train_base, train_cf = collect_paired_token_activations(
                    model, tokenizer, train_pool,
                    layer_idx=rank_layer, hook_point="resid_post",
                    position_key="answer_start",
                    desc_prefix=f"{variant} s{seed} rank train",
                    token_position_fn=compute_token_positions,
                )
                test_base, test_cf = collect_paired_token_activations(
                    model, tokenizer, test_data,
                    layer_idx=rank_layer, hook_point="resid_post",
                    position_key="answer_start",
                    desc_prefix=f"{variant} s{seed} rank test",
                    token_position_fn=compute_token_positions,
                )
                true_diff = (test_cf - test_base).astype(np.float32)
                pca_info = compute_pca_basis(train_base, train_cf, rank=max(target_rank, 16))

                rank_flip = 0.0
                rank_met = {}
                if target_rank <= pca_info["Vt"].shape[0]:
                    basis = pca_info["Vt"][:target_rank]
                    projected = ((true_diff @ basis.T) @ basis).astype(np.float32)
                    rank_met = run_answer_onset_delta_intervention(
                        model, tokenizer, test_data,
                        layer_idx=rank_layer, hook_point="resid_post",
                        deltas=projected,
                        baseline_outputs=base_outputs,
                        gold_base_ids=gold_base_ids,
                        gold_cf_ids=gold_cf_ids,
                        parse_fn=parse_answer,
                        token_position_fn=compute_token_positions,
                        return_records=True,
                    )
                    rank_met = add_wilson(rank_met)
                    rank_flip = float(rank_met["flip_to_cf_rate"])

                print(f"      rank-{target_rank}@L{rank_layer}={rank_flip:.3f}")

                # ── probe at B-2 ─────────────────────────────────────
                probe_acc = 0.0
                if b_minus_2 >= 0:
                    p_train_base, p_train_cf = collect_paired_token_activations(
                        model, tokenizer, train_pool,
                        layer_idx=b_minus_2, hook_point="resid_post",
                        position_key="answer_start",
                        desc_prefix=f"{variant} s{seed} probe train L{b_minus_2}",
                        token_position_fn=compute_token_positions,
                    )
                    p_test_base, p_test_cf = collect_paired_token_activations(
                        model, tokenizer, test_data,
                        layer_idx=b_minus_2, hook_point="resid_post",
                        position_key="answer_start",
                        desc_prefix=f"{variant} s{seed} probe test L{b_minus_2}",
                        token_position_fn=compute_token_positions,
                    )
                    n_train = len(train_pool)
                    n_test = len(test_data)
                    train_labels = np.zeros(n_train, dtype=np.int32)
                    test_labels = np.zeros(n_test, dtype=np.int32)
                    probe_acc = train_probe(
                        p_train_base, p_train_cf,
                        p_test_base, p_test_cf,
                        train_labels, test_labels,
                    )

                print(f"      probe@L{b_minus_2}={probe_acc:.3f}")

                # ── store seed results ───────────────────────────────
                seed_result = {
                    "seed": int(seed),
                    "variant": variant,
                    "model": model_name,
                    "baseline": {
                        "base_exact_match": float(base_eval["exact_match"]),
                        "cf_exact_match": float(cf_eval["exact_match"]),
                    },
                    "detected_boundary": int(detected_boundary) if detected_boundary is not None else None,
                    "best_layer": int(best_layer) if best_layer is not None else None,
                    "wr_at_known_boundary": float(wr_at_boundary),
                    "layer_flips": {str(l): float(v) for l, v in sorted(layer_flips.items())},
                    "rank_layer": int(rank_layer),
                    "rank_k": int(target_rank),
                    "rank_flip": float(rank_flip),
                    "probe_layer": int(b_minus_2),
                    "probe_acc": float(probe_acc),
                }
                save_json(seed_dir / "summary.json", seed_result)

                if boundary_layer in layer_metrics:
                    seed_wr_metrics[seed] = layer_metrics[boundary_layer]
                if rank_met:
                    seed_rank_metrics[seed] = rank_met

                seed_boundaries.append(detected_boundary)
                seed_probe_accs.append(probe_acc)

                row = {
                    "model": model_name,
                    "variant": variant,
                    "seed": int(seed),
                    "base_EM": float(base_eval["exact_match"]),
                    "cf_EM": float(cf_eval["exact_match"]),
                    "detected_boundary": detected_boundary,
                    "WR_at_known_boundary": float(wr_at_boundary),
                    "best_WR": float(max(layer_flips.values())) if layer_flips else 0.0,
                    f"rank_{target_rank}_flip": float(rank_flip),
                    f"probe_L{b_minus_2}": float(probe_acc),
                }
                seed_rows.append(row)
                all_rows.append(row)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # ── variant aggregate ────────────────────────────────────
            wr_agg = aggregate_seed_metrics(seed_wr_metrics, n_boot=args.bootstrap_samples, seed=101)
            rank_agg = aggregate_seed_metrics(seed_rank_metrics, n_boot=args.bootstrap_samples, seed=102)

            boundary_values = [b for b in seed_boundaries if b is not None]
            boundary_mode = max(set(boundary_values), key=boundary_values.count) if boundary_values else None

            variant_summary = {
                "variant": variant,
                "model": model_name,
                "boundary_layer_mode": boundary_mode,
                "wr_at_known_boundary": wr_agg,
                "rank_aggregate": rank_agg,
                "mean_probe_acc": float(np.mean(seed_probe_accs)) if seed_probe_accs else 0.0,
                "per_seed": seed_rows,
            }
            save_json(variant_dir / "summary.json", variant_summary)

        # ── cleanup model ────────────────────────────────────────────
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── final summary ────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / "all_rows.csv", index=False)

    # Build compact summary per model×variant
    compact_rows = []
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        mdf = df[df["model"] == model_name]
        for variant in variants:
            vdf = mdf[mdf["variant"] == variant]
            if vdf.empty:
                continue
            wr_col = "WR_at_known_boundary"
            rank_col = f"rank_{spec['target_rank']}_flip"
            probe_col = f"probe_L{spec['boundary_layer'] - 2}"

            boundaries = vdf["detected_boundary"].dropna().astype(int).tolist()
            boundary_mode = max(set(boundaries), key=boundaries.count) if boundaries else None

            compact_rows.append({
                "model": model_name,
                "variant": variant,
                "boundary_mode": boundary_mode,
                "known_boundary": spec["boundary_layer"],
                "boundary_preserved": (
                    boundary_mode is not None
                    and abs(boundary_mode - spec["boundary_layer"]) <= 1
                ),
                "WR_flip_mean": float(vdf[wr_col].mean()),
                "WR_flip_min": float(vdf[wr_col].min()),
                "best_WR_mean": float(vdf["best_WR"].mean()),
                f"rank_{spec['target_rank']}_flip_mean": float(vdf[rank_col].mean()) if rank_col in vdf.columns else None,
                "probe_acc_mean": float(vdf[probe_col].mean()) if probe_col in vdf.columns else None,
            })

    compact_df = pd.DataFrame(compact_rows)
    compact_df.to_csv(output_dir / "compact_summary.csv", index=False)

    # ── gate evaluation ──────────────────────────────────────────────────
    gate_results = {}
    for model_name in model_names:
        mc = compact_df[compact_df["model"] == model_name]
        passed = mc[mc["WR_flip_mean"] >= 0.50]
        total = len(mc)
        n_pass = len(passed)
        gate_results[model_name] = {
            "total_variants": total,
            "variants_passing_wr50": n_pass,
            "pass_rate": float(n_pass / total) if total > 0 else 0.0,
            "gate_passed": n_pass >= 8,
            "passing_variants": passed["variant"].tolist(),
            "failing_variants": mc[mc["WR_flip_mean"] < 0.50]["variant"].tolist(),
        }

    summary = {
        "config": {
            "models": model_names,
            "variants": variants,
            "seeds": seeds,
            "train_pool": args.train_pool,
            "test_samples": args.test_samples,
            "git_commit": get_git_commit(REPO_ROOT),
            "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        },
        "gate_evaluation": gate_results,
        "artifacts": {
            "all_rows": str(output_dir / "all_rows.csv"),
            "compact_summary": str(output_dir / "compact_summary.csv"),
        },
    }
    save_json(output_dir / "summary.json", summary)

    # ── print summary ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("INTERFACE INVARIANCE — GATE EVALUATION")
    print(f"{'='*60}")
    for model_name, gate in gate_results.items():
        status = "PASS" if gate["gate_passed"] else "FAIL"
        print(f"  {model_name}: {gate['variants_passing_wr50']}/{gate['total_variants']} "
              f"variants with WR >= 0.50 — [{status}]")
        if gate["failing_variants"]:
            print(f"    failing: {gate['failing_variants']}")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
