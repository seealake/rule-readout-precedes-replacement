"""Stage C runner: control-state extension with strict interface control."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from run_mechanism_deep_dive import (  # noqa: E402
    _aggregate_rank_metrics,
    _aggregate_scalar_with_bootstrap,
    _build_eval_context,
    _clip_unit,
    _run_head_concentration,
    _run_intrinsic_dimension,
    _run_rank_sweep,
    _taxonomy_label,
)
from run_task_generality_suite import (  # noqa: E402
    _collect_probe_activations_multi_layer,
    _fit_binary_probe,
)
from supplement_experiment_utils import (  # noqa: E402
    aggregate_seed_metrics,
    get_git_commit,
    load_json,
    parse_int_list,
    save_json,
)
from src.interventions.experiment_utils import (  # noqa: E402
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.model_configs import load_model_from_config  # noqa: E402
from src.reporting.statistics import bootstrap_confidence_interval  # noqa: E402
from src.runtime import configure_hf_environment  # noqa: E402


configure_hf_environment()


DEFAULT_TASKS = ["evidence_selection", "persona_rule_conflict"]
DEFAULT_PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29]
DEFAULT_BOUNDARY_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29]
DEFAULT_SWEEP_RANKS = [1, 2, 4, 8]
DEFAULT_MECHANISM_RANKS = [1, 2, 4, 6, 8, 12, 16, 32, 64]
DEFAULT_SEEDS = [42, 123, 777]
INTRINSIC_BOOTSTRAP_CAP = 1000
READABLE_THRESHOLD = 0.75
RULESWITCH_BASELINE = {"rank_2": 0.567, "top1": 0.990, "top3": 1.000}

TASK_SPECS = {
    "evidence_selection": {
        "generator_module": "src.datasets.evidence_selection.generator",
        "evaluate_module": "src.datasets.evidence_selection.evaluate",
    },
    "persona_rule_conflict": {
        "generator_module": "src.datasets.persona_rule_conflict.generator",
        "evaluate_module": "src.datasets.persona_rule_conflict.evaluate",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage C control-state extension")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--output-root", default="runs/control_state")
    parser.add_argument("--timestamp", default=None)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--gate-seed", type=int, default=42)
    parser.add_argument("--pilot-samples", type=int, default=20)
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--probe-layers", default=",".join(str(layer) for layer in DEFAULT_PROBE_LAYERS))
    parser.add_argument("--boundary-layers", default=",".join(str(layer) for layer in DEFAULT_BOUNDARY_LAYERS))
    parser.add_argument("--sweep-ranks", default=",".join(str(rank) for rank in DEFAULT_SWEEP_RANKS))
    parser.add_argument("--mechanism-ranks", default=",".join(str(rank) for rank in DEFAULT_MECHANISM_RANKS))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--reuse-audit-gates-timestamp", default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.pilot_samples = 8
    args.train_samples = 128
    args.test_samples = 24
    args.batch_size = 2
    args.bootstrap_samples = 500
    args.probe_layers = "0,5,9,14,17"
    args.boundary_layers = "0,5,9,14,17"
    args.sweep_ranks = "1,2,4"
    args.mechanism_ranks = "1,2,4,8"


def _load_modules(task_name: str):
    spec = TASK_SPECS[task_name]
    generator = importlib.import_module(spec["generator_module"])
    evaluate = importlib.import_module(spec["evaluate_module"])
    return generator, evaluate


def _build_output_dirs(output_root: Path, task_name: str, timestamp: str) -> Path:
    task_dir = output_root / task_name / timestamp
    task_dir.mkdir(parents=True, exist_ok=True)
    return task_dir


def _load_prior_stagec_summary(*, output_root: Path, task_name: str, timestamp: str) -> dict[str, Any]:
    summary_path = output_root / task_name / timestamp / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Prior Stage C summary not found for {task_name}: {summary_path}")
    payload = load_json(summary_path)
    if not isinstance(payload, dict):
        raise ValueError(f"Prior Stage C summary has unexpected shape: {summary_path}")
    return payload


def _write_seed_intermediates(
    *,
    output_dir: Path,
    task_name: str,
    seed: int,
    split_meta: dict[str, Any],
    baseline: dict[str, Any],
    boundary_layer: int,
    best_layer: int,
    whole_sweep: dict[int, dict[str, Any]],
    probe_summary: dict[int, dict[str, Any]],
    probe_band: dict[str, Any],
    late_family: dict[str, Any],
    mechanism: dict[str, Any],
    transfer: dict[str, Any],
) -> None:
    seed_dir = output_dir / "per_seed" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        seed_dir / "phase_a.json",
        {
            "task": task_name,
            "seed": int(seed),
            "split_meta": split_meta,
            "baseline": baseline,
            "boundary_layer": int(boundary_layer),
            "best_layer": int(best_layer),
            "whole_sweep": {str(layer): metrics for layer, metrics in whole_sweep.items()},
        },
    )
    save_json(
        seed_dir / "mechanism.json",
        {
            "task": task_name,
            "seed": int(seed),
            "boundary_layer": int(boundary_layer),
            "probe_summary": {str(layer): metrics for layer, metrics in probe_summary.items()},
            "probe_band": probe_band,
            "late_family": late_family,
            "mechanism": mechanism,
        },
    )
    save_json(
        seed_dir / "transfer.json",
        {
            "task": task_name,
            "seed": int(seed),
            "boundary_layer": int(boundary_layer),
            "transfer": transfer,
        },
    )


def _generate_support_aware_split(
    *,
    generator,
    train_total_samples: int,
    test_samples: int,
    split_seed: int,
    prompt_variant: str = "output",
    template_variant: str = "t1_current",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    try:
        train_data, test_data, split_meta = generator.generate_disjoint_random_train_test(
            train_total_samples=train_total_samples,
            test_samples=test_samples,
            split_seed=split_seed,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        split_meta["requested_train_total_samples"] = int(train_total_samples)
        split_meta["requested_test_samples"] = int(test_samples)
        split_meta.setdefault("train_repeated_samples", 0)
        return train_data, test_data, split_meta
    except ValueError as exc:
        message = str(exc)
        if "estimated support" not in message:
            raise
        capacity = int(generator.estimate_unique_support_size())
        unique_train_target = min(train_total_samples, capacity - test_samples)
        if unique_train_target <= 0:
            raise ValueError(
                f"Requested {train_total_samples} train and {test_samples} test samples for this task, "
                f"but the estimated support is only {capacity}"
            ) from exc
        unique_train, test_data, split_meta = generator.generate_disjoint_random_train_test(
            train_total_samples=unique_train_target,
            test_samples=test_samples,
            split_seed=split_seed,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        repeat_count = train_total_samples - unique_train_target
        if repeat_count > 0:
            rng = np.random.default_rng(split_seed + 991)
            repeat_indices = rng.integers(0, unique_train_target, size=repeat_count)
            repeated = [copy.deepcopy(unique_train[int(index)]) for index in repeat_indices]
            train_data = unique_train + repeated
        else:
            train_data = unique_train

        stable_key_fn = getattr(generator, "stable_sample_key", None)
        if callable(stable_key_fn):
            train_keys = {stable_key_fn(sample) for sample in train_data}
            test_keys = {stable_key_fn(sample) for sample in test_data}
            split_meta["train_unique_samples"] = int(len(train_keys))
            split_meta["overlap_unique_samples"] = int(len(train_keys & test_keys))
        split_meta["mode"] = "disjoint_support_with_train_repeats"
        split_meta["fallback_reason"] = message
        split_meta["support_size"] = int(capacity)
        split_meta["train_total_samples"] = int(len(train_data))
        split_meta["train_repeated_samples"] = int(repeat_count)
        split_meta["test_samples"] = int(len(test_data))
        split_meta["requested_train_total_samples"] = int(train_total_samples)
        split_meta["requested_test_samples"] = int(test_samples)
        return train_data, test_data, split_meta


def _extract_answer_token_span(chat_text: str, answer_text: str, *, spaced: bool) -> tuple[int, int] | None:
    suffix = f"Output:{' ' if spaced else ''}{answer_text}"
    start = chat_text.rfind(suffix)
    if start < 0:
        return None
    answer_start = start + len("Output:") + (1 if spaced else 0)
    return answer_start, answer_start + len(answer_text)


def _count_answer_tokens_under_chat(tokenizer, prompt_with_answer: str, answer_text: str, *, spaced: bool) -> dict[str, Any]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        chat_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_with_answer}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        chat_text = prompt_with_answer
    encoding = tokenizer(chat_text, return_offsets_mapping=True)
    span = _extract_answer_token_span(chat_text, answer_text, spaced=spaced)
    if span is None:
        return {"count": 0, "token_ids": [], "tokens": []}
    token_ids = []
    tokens = []
    for token_id, token, (start, end) in zip(
        encoding["input_ids"],
        tokenizer.convert_ids_to_tokens(encoding["input_ids"]),
        encoding["offset_mapping"],
    ):
        if start < span[1] and end > span[0]:
            token_ids.append(int(token_id))
            tokens.append(token)
    return {"count": len(token_ids), "token_ids": token_ids, "tokens": tokens}


def _run_tokenizer_audit(generator, tokenizer, *, pilot_samples: int, seed: int) -> dict[str, Any]:
    pilot = generator.generate_dataset(
        n_samples=pilot_samples,
        seed=seed,
        prompt_variant="output",
        template_variant="t1_current",
    )
    failures = 0
    rows = []
    for sample in pilot:
        sample_failure = False
        checks = []
        for prompt_text, answer_text, label in [
            (sample["prompt"], sample["gold_answer"], "base_gold"),
            (sample["cf_prompt"], sample["cf_answer"], "cf_gold"),
        ]:
            spaced = _count_answer_tokens_under_chat(tokenizer, prompt_text + f" {answer_text}", answer_text, spaced=True)
            no_space = _count_answer_tokens_under_chat(tokenizer, prompt_text + answer_text, answer_text, spaced=False)
            clean = spaced["count"] == 1 and no_space["count"] == 1
            if not clean:
                sample_failure = True
            checks.append(
                {
                    "label": label,
                    "answer_text": answer_text,
                    "spaced": spaced,
                    "no_space": no_space,
                    "clean": clean,
                }
            )
        if sample_failure:
            failures += 1
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "failed": sample_failure,
                "checks": checks,
            }
        )
    passed = failures <= 1
    return {
        "passed": passed,
        "pilot_samples": pilot_samples,
        "required_clean_samples": 18 if pilot_samples >= 20 else max(pilot_samples - 1, 1),
        "failed_samples": failures,
        "rows": rows,
        "failure_message": None if passed else "tokenizer audit failed - task infeasible under matched-surface protocol",
    }


def _parsed_outputs(outputs: list[str], parse_fn, valid_symbols: set[str] | None) -> list[str]:
    return [parse_fn(output, valid_symbols=valid_symbols) for output in outputs]


def _gate_one(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    batch_size: int,
    evaluate_batch,
    parse_fn,
) -> dict[str, Any]:
    valid_symbols = set(test_data[0]["valid_output_symbols"])
    base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
    cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=batch_size)
    base_eval = evaluate_batch(base_outputs, [sample["gold_answer"] for sample in test_data], valid_symbols=valid_symbols)
    cf_eval = evaluate_batch(cf_outputs, [sample["cf_answer"] for sample in test_data], valid_symbols=valid_symbols)
    return {
        "passed": float(base_eval["exact_match"]) >= 0.75,
        "base_exact_match": float(base_eval["exact_match"]),
        "cf_exact_match": float(cf_eval["exact_match"]),
        "base_parsed": _parsed_outputs(base_outputs, parse_fn, valid_symbols),
        "cf_parsed": _parsed_outputs(cf_outputs, parse_fn, valid_symbols),
        "base_outputs": base_outputs,
        "cf_outputs": cf_outputs,
    }


def _gate_two(gate_one: dict[str, Any]) -> dict[str, Any]:
    mismatches = [
        base != cf
        for base, cf in zip(gate_one["base_parsed"], gate_one["cf_parsed"])
    ]
    mismatch_rate = float(np.mean(mismatches)) if mismatches else 0.0
    return {
        "passed": mismatch_rate >= 0.80,
        "paired_first_token_mismatch_rate": mismatch_rate,
        "n_pairs": len(mismatches),
    }


def _boundary_from_sweep(layer_metrics: dict[int, dict[str, Any]]) -> tuple[int, int, float]:
    best_layer = max(layer_metrics, key=lambda layer_idx: layer_metrics[layer_idx]["flip_to_cf_rate"])
    best_rate = float(layer_metrics[best_layer]["flip_to_cf_rate"])
    threshold = 0.75 * best_rate
    boundary_layer = next(
        layer_idx for layer_idx in sorted(layer_metrics) if float(layer_metrics[layer_idx]["flip_to_cf_rate"]) >= threshold
    )
    return boundary_layer, best_layer, best_rate


def _random_orthonormal_basis(d_model: int, rank: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((d_model, rank), dtype=np.float32)
    q, _ = np.linalg.qr(matrix)
    return q[:, :rank].T.astype(np.float32)


def _mean_boot(values: list[float], *, n_boot: int, seed: int) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    stats = bootstrap_confidence_interval(np.asarray(values, dtype=np.float64), n_boot=n_boot, seed=seed)
    return {"mean": float(stats["mean"]), "low": float(stats["low"]), "high": float(stats["high"])}


def _summarize_probe_band(
    probe_summary: dict[int, dict[str, Any]],
    *,
    boundary_layer: int,
) -> dict[str, Any]:
    readable_layers = [
        layer for layer, metrics in sorted(probe_summary.items())
        if float(metrics["test_acc"]) >= READABLE_THRESHOLD
    ]
    layers_at_least_three_earlier = [layer for layer in readable_layers if layer <= boundary_layer - 3]
    earliest_any = readable_layers[0] if readable_layers else None
    earliest_three_earlier = layers_at_least_three_earlier[0] if layers_at_least_three_earlier else None
    return {
        "readable_layers": readable_layers,
        "earliest_readable_layer": earliest_any,
        "earliest_layer_at_least_three_before_boundary": earliest_three_earlier,
        "has_readout_causal_band": earliest_three_earlier is not None,
    }


def _classify_task_outcome(*, boundary_layer_mode: int | None, whole_boundary_mean: float, readout_band_rate: float) -> str:
    if boundary_layer_mode is None:
        return "gates_passed_no_detected_boundary"
    if whole_boundary_mean < 0.50 or readout_band_rate <= 0.0:
        return "gates_passed_no_stage_positive"
    if boundary_layer_mode >= 14:
        return "mainline_positive"
    if 5 <= boundary_layer_mode <= 13:
        return "early_boundary_positive"
    return "gates_passed_no_stage_positive"


def _stagec_taxonomy(
    *,
    raw_stageb2_label: str,
    whole_residual: float,
    best_linear: float,
    top1_share_wr: float,
    sat_rank: int | None,
    two_nn_mean: float,
) -> str:
    if raw_stageb2_label == "mean-vector-like":
        return "concentrated+low-rank"
    if raw_stageb2_label == "distributed":
        return "non-linear"
    if raw_stageb2_label == "weak-distributed":
        if whole_residual > 0 and best_linear >= 0.30 * whole_residual:
            return "weak-distributed+partially-linear"
        if top1_share_wr <= 0.25 and (sat_rank or 0) >= 16 and two_nn_mean >= 8.0:
            return "non-linear"
    return "unresolved"


def _basis_type_for_transfer(taxonomy: str) -> str:
    if taxonomy == "concentrated+low-rank":
        return "mean-vector"
    return "rank-2"


def _apply_basis_transfer(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    layer_idx: int,
    basis_type: str,
    basis: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
    eval_context: dict[str, Any],
    parse_fn,
    token_position_fn,
) -> dict[str, Any]:
    test_deltas = (test_cf - test_base).astype(np.float32)
    if basis_type == "rank-2":
        projected = ((test_deltas @ basis.T) @ basis).astype(np.float32)
    elif basis_type == "mean-vector":
        projected = np.repeat(basis[None, :], len(test_data), axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unknown basis_type: {basis_type}")
    return run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        deltas=projected,
        baseline_outputs=eval_context["baseline_outputs"],
        gold_base_ids=eval_context["gold_base_ids"],
        gold_cf_ids=eval_context["gold_cf_ids"],
        parse_fn=parse_fn,
        token_position_fn=token_position_fn,
        return_records=True,
    )


def _compute_ruleswitch_reference(
    *,
    seed: int,
    model,
    tokenizer,
    batch_size: int,
    boundary_layers: list[int],
    cache: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if seed in cache:
        return cache[seed]
    from src.datasets.ruleswitch import evaluate as rs_evaluate
    from src.datasets.ruleswitch import generator as rs_generator

    train_target = 1000
    test_target = 90
    try:
        train_data, test_data, split_meta = rs_generator.generate_disjoint_random_train_test(
            train_total_samples=train_target,
            test_samples=test_target,
            split_seed=seed,
            task_version="v2.2",
            prompt_variant="output",
            template_variant="t1_current",
        )
        split_meta["train_unique_pool_samples"] = int(len(train_data))
        split_meta["train_repeated_samples"] = 0
    except ValueError as exc:
        message = str(exc)
        if "estimated support" not in message:
            raise
        capacity = rs_generator.estimate_unique_support_size("v2.2")
        unique_train_target = min(train_target, capacity - test_target)
        unique_train, test_data, split_meta = rs_generator.generate_disjoint_random_train_test(
            train_total_samples=unique_train_target,
            test_samples=test_target,
            split_seed=seed,
            task_version="v2.2",
            prompt_variant="output",
            template_variant="t1_current",
        )
        repeat_count = train_target - unique_train_target
        if repeat_count > 0:
            rng = np.random.default_rng(seed + 991)
            repeat_indices = rng.integers(0, unique_train_target, size=repeat_count)
            repeated = [copy.deepcopy(unique_train[int(index)]) for index in repeat_indices]
            train_data = unique_train + repeated
        else:
            train_data = unique_train
        split_meta["mode"] = "disjoint_random_support_with_train_repeats"
        split_meta["fallback_reason"] = message
        split_meta["train_unique_pool_samples"] = int(unique_train_target)
        split_meta["train_repeated_samples"] = int(repeat_count)
    split_meta["requested_train_pool_samples"] = int(train_target)
    split_meta["requested_test_samples"] = int(test_target)
    split_meta["actual_train_pool_samples"] = int(len(train_data))
    split_meta["actual_test_samples"] = int(len(test_data))
    eval_context = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)
    sweep = {}
    for layer_idx in boundary_layers:
        cf_sequences = cache_sequence_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            prompt_key="cf_prompt",
            desc=f"ruleswitch seed {seed} cache L{layer_idx}",
        )
        sweep[layer_idx] = run_answer_onset_window_patching(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            source_sequences=cf_sequences,
            source_prompt_key="cf_prompt",
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            parse_fn=rs_evaluate.parse_answer,
            token_position_fn=rs_generator.compute_token_positions,
            return_records=True,
        )
    boundary_layer, best_layer, best_rate = _boundary_from_sweep(sweep)
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=boundary_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ruleswitch seed {seed} train",
        token_position_fn=rs_generator.compute_token_positions,
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=boundary_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ruleswitch seed {seed} test",
        token_position_fn=rs_generator.compute_token_positions,
    )
    pca = compute_pca_basis(train_base, train_cf, rank=2)
    cache[seed] = {
        "split_meta": split_meta,
        "boundary_layer": boundary_layer,
        "best_layer": best_layer,
        "best_whole_rate": best_rate,
        "eval_context": eval_context,
        "test_data": test_data,
        "train_base": train_base,
        "train_cf": train_cf,
        "test_base": test_base,
        "test_cf": test_cf,
        "rank2_basis": pca["Vt"][:2].astype(np.float32),
        "mean_vector": np.mean(train_cf - train_base, axis=0).astype(np.float32),
        "parse_fn": rs_evaluate.parse_answer,
        "token_position_fn": rs_generator.compute_token_positions,
    }
    return cache[seed]


def _run_task_full_sweep(
    *,
    task_name: str,
    generator,
    evaluate,
    model,
    tokenizer,
    output_dir: Path,
    seeds: list[int],
    train_samples: int,
    test_samples: int,
    batch_size: int,
    boundary_layers: list[int],
    probe_layers: list[int],
    sweep_ranks: list[int],
    mechanism_ranks: list[int],
    bootstrap_samples: int,
    ruleswitch_cache: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    phase_a_rows: list[dict[str, Any]] = []
    phase_b_rows: list[dict[str, Any]] = []
    late_family_rows: list[dict[str, Any]] = []
    mechanism_rank_seed_metrics: dict[int, dict[int, dict[str, Any]]] = {}
    mechanism_whole_seed_metrics: dict[int, dict[str, Any]] = {}
    transfer_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    concentration_rows: list[dict[str, Any]] = []
    intrinsic_rows: list[dict[str, Any]] = []
    saturation_per_seed: list[int] = []

    for seed in seeds:
        print(f"[stage-c] {task_name}: seed {seed} start", flush=True)
        train_data, test_data, split_meta = _generate_support_aware_split(
            generator=generator,
            train_total_samples=train_samples,
            test_samples=test_samples,
            split_seed=seed,
            prompt_variant="output",
            template_variant="t1_current",
        )
        valid_symbols = set(test_data[0]["valid_output_symbols"])
        base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
        cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=batch_size)
        base_eval = evaluate.evaluate_batch(base_outputs, [sample["gold_answer"] for sample in test_data], valid_symbols=valid_symbols)
        cf_eval = evaluate.evaluate_batch(cf_outputs, [sample["cf_answer"] for sample in test_data], valid_symbols=valid_symbols)
        gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
        gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

        sweep = {}
        for layer_idx in boundary_layers:
            cf_sequences = cache_sequence_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=layer_idx,
                hook_point="resid_post",
                prompt_key="cf_prompt",
                desc=f"{task_name} seed {seed} cache L{layer_idx}",
            )
            metrics = run_answer_onset_window_patching(
                model,
                tokenizer,
                test_data,
                layer_idx=layer_idx,
                hook_point="resid_post",
                source_sequences=cf_sequences,
                source_prompt_key="cf_prompt",
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                parse_fn=evaluate.parse_answer,
                token_position_fn=generator.compute_token_positions,
                return_records=True,
            )
            sweep[layer_idx] = metrics
            phase_a_rows.append(
                {
                    "task": task_name,
                    "seed": seed,
                    "layer": layer_idx,
                    "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                    "cf_preferred_rate": float(metrics["cf_preferred_rate"]),
                }
            )

        boundary_layer, best_layer, best_whole_rate = _boundary_from_sweep(sweep)
        probe_train_base = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            train_data,
            probe_layers=probe_layers,
            prompt_key="prompt",
            token_position_fn=generator.compute_token_positions,
        )
        probe_train_cf = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            train_data,
            probe_layers=probe_layers,
            prompt_key="cf_prompt",
            token_position_fn=generator.compute_token_positions,
        )
        probe_test_base = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            test_data,
            probe_layers=probe_layers,
            prompt_key="prompt",
            token_position_fn=generator.compute_token_positions,
        )
        probe_test_cf = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            test_data,
            probe_layers=probe_layers,
            prompt_key="cf_prompt",
            token_position_fn=generator.compute_token_positions,
        )

        probe_summary = {}
        for layer_idx in probe_layers:
            probe = _fit_binary_probe(
                probe_train_base[layer_idx],
                probe_train_cf[layer_idx],
                probe_test_base[layer_idx],
                probe_test_cf[layer_idx],
            )
            probe_summary[layer_idx] = probe
            phase_b_rows.append(
                {
                    "task": task_name,
                    "seed": seed,
                    "layer": layer_idx,
                    "test_acc": float(probe["test_acc"]),
                    "train_acc": float(probe["train_acc"]),
                }
            )

        probe_band = _summarize_probe_band(probe_summary, boundary_layer=boundary_layer)
        train_base_boundary, train_cf_boundary = collect_paired_token_activations(
            model,
            tokenizer,
            train_data,
            layer_idx=boundary_layer,
            hook_point="resid_post",
            position_key="answer_start",
            desc_prefix=f"{task_name} seed {seed} family train",
            token_position_fn=generator.compute_token_positions,
        )
        test_base_boundary, test_cf_boundary = collect_paired_token_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=boundary_layer,
            hook_point="resid_post",
            position_key="answer_start",
            desc_prefix=f"{task_name} seed {seed} family test",
            token_position_fn=generator.compute_token_positions,
        )

        eval_context = {
            "baseline_outputs": base_outputs,
            "gold_base_ids": gold_base_ids,
            "gold_cf_ids": gold_cf_ids,
        }
        test_true_diff = (test_cf_boundary - test_base_boundary).astype(np.float32)
        pca_info = compute_pca_basis(train_base_boundary, train_cf_boundary, rank=max(sweep_ranks))
        late_family = {"pca": {}, "random": {}}
        for rank in sweep_ranks:
            basis = pca_info["Vt"][:rank]
            projected = ((test_true_diff @ basis.T) @ basis).astype(np.float32)
            metric = run_answer_onset_delta_intervention(
                model,
                tokenizer,
                test_data,
                layer_idx=boundary_layer,
                hook_point="resid_post",
                deltas=projected,
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                parse_fn=evaluate.parse_answer,
                token_position_fn=generator.compute_token_positions,
                return_records=True,
            )
            late_family["pca"][f"rank_{rank}"] = metric
            late_family_rows.append(
                {
                    "task": task_name,
                    "seed": seed,
                    "method": f"pca_rank_{rank}",
                    "flip_to_cf_rate": float(metric["flip_to_cf_rate"]),
                }
            )
            random_basis = _random_orthonormal_basis(test_true_diff.shape[1], rank, seed=seed * 97 + rank)
            random_projected = ((test_true_diff @ random_basis.T) @ random_basis).astype(np.float32)
            random_metric = run_answer_onset_delta_intervention(
                model,
                tokenizer,
                test_data,
                layer_idx=boundary_layer,
                hook_point="resid_post",
                deltas=random_projected,
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                parse_fn=evaluate.parse_answer,
                token_position_fn=generator.compute_token_positions,
                return_records=True,
            )
            late_family["random"][f"rank_{rank}"] = random_metric
            late_family_rows.append(
                {
                    "task": task_name,
                    "seed": seed,
                    "method": f"random_rank_{rank}",
                    "flip_to_cf_rate": float(random_metric["flip_to_cf_rate"]),
                }
            )

        mean_vector = np.mean(train_cf_boundary - train_base_boundary, axis=0).astype(np.float32)
        mean_metric = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=boundary_layer,
            hook_point="resid_post",
            deltas=np.repeat(mean_vector[None, :], len(test_data), axis=0),
            baseline_outputs=base_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
            parse_fn=evaluate.parse_answer,
            token_position_fn=generator.compute_token_positions,
            return_records=True,
        )
        late_family["mean_vector"] = mean_metric
        late_family_rows.append(
            {
                "task": task_name,
                "seed": seed,
                "method": "mean_vector",
                "flip_to_cf_rate": float(mean_metric["flip_to_cf_rate"]),
            }
        )

        intrinsic = _run_intrinsic_dimension(
            train_cf_boundary - train_base_boundary,
            bootstrap_samples=min(bootstrap_samples, INTRINSIC_BOOTSTRAP_CAP),
            seed=seed,
        )
        mechanism_whole, mechanism_ranks, saturation_rank, rank_rows = _run_rank_sweep(
            model,
            tokenizer,
            train_base_boundary,
            train_cf_boundary,
            test_base_boundary,
            test_cf_boundary,
            test_data,
            layer_idx=boundary_layer,
            batch_size=batch_size,
            rank_grid=mechanism_ranks,
            eval_context=_build_eval_context(model, tokenizer, test_data, batch_size=batch_size),
        )
        concentration, concentration_df = _run_head_concentration(
            model,
            tokenizer,
            test_data,
            layer_idx=boundary_layer,
            batch_size=batch_size,
            eval_context=_build_eval_context(model, tokenizer, test_data, batch_size=batch_size),
            whole_residual_rate=float(mechanism_whole["flip_to_cf_rate"]),
        )
        mechanism_rank_seed_metrics[seed] = mechanism_ranks
        mechanism_whole_seed_metrics[seed] = mechanism_whole
        concentration_rows.append(
            {
                "seed": seed,
                "top1_share_wr": float(concentration["top1_share_of_whole_residual"]),
                "top3_share_wr": float(concentration["top3_share_of_whole_residual"]),
                "top5_share_wr": float(concentration["top5_share_of_whole_residual"]),
                "top_head_idx": concentration["top_head_idx"],
            }
        )
        intrinsic_rows.append(
            {
                "seed": seed,
                "two_nn_mean": float(intrinsic["two_nn_report_value"]),
                "participation_ratio": float(intrinsic["participation_ratio"]),
                "pca_rank_90": int(intrinsic["pca_rank_90"]),
                "pca_rank_95": int(intrinsic["pca_rank_95"]),
            }
        )
        if saturation_rank is not None:
            saturation_per_seed.append(int(saturation_rank))

        ruleswitch_ref = _compute_ruleswitch_reference(
            seed=seed,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            boundary_layers=boundary_layers,
            cache=ruleswitch_cache,
        )
        task_basis_type = "mean-vector" if float(mean_metric["flip_to_cf_rate"]) >= float(late_family["pca"].get("rank_2", {"flip_to_cf_rate": 0.0})["flip_to_cf_rate"]) else "rank-2"
        task_basis = mean_vector if task_basis_type == "mean-vector" else pca_info["Vt"][:2].astype(np.float32)
        rs_to_task = _apply_basis_transfer(
            model,
            tokenizer,
            test_data,
            layer_idx=boundary_layer,
            basis_type="rank-2",
            basis=ruleswitch_ref["rank2_basis"],
            test_base=test_base_boundary,
            test_cf=test_cf_boundary,
            eval_context=eval_context,
            parse_fn=evaluate.parse_answer,
            token_position_fn=generator.compute_token_positions,
        )
        task_to_rs = _apply_basis_transfer(
            model,
            tokenizer,
            ruleswitch_ref["test_data"],
            layer_idx=ruleswitch_ref["boundary_layer"],
            basis_type=task_basis_type,
            basis=task_basis,
            test_base=ruleswitch_ref["test_base"],
            test_cf=ruleswitch_ref["test_cf"],
            eval_context=ruleswitch_ref["eval_context"],
            parse_fn=ruleswitch_ref["parse_fn"],
            token_position_fn=ruleswitch_ref["token_position_fn"],
        )
        transfer_rows.append(
            {
                "task": task_name,
                "seed": seed,
                "direction": "ruleswitch_rank2_to_task",
                "flip_to_cf_rate": float(rs_to_task["flip_to_cf_rate"]),
            }
        )
        transfer_rows.append(
            {
                "task": task_name,
                "seed": seed,
                "direction": f"task_{task_basis_type}_to_ruleswitch",
                "flip_to_cf_rate": float(task_to_rs["flip_to_cf_rate"]),
            }
        )

        per_seed[str(seed)] = {
            "split_meta": split_meta,
            "baseline": {
                "base_exact_match": float(base_eval["exact_match"]),
                "cf_exact_match": float(cf_eval["exact_match"]),
            },
            "boundary_layer": int(boundary_layer),
            "best_layer": int(best_layer),
            "whole_sweep": {str(layer): metrics for layer, metrics in sweep.items()},
            "probe_summary": {str(layer): metrics for layer, metrics in probe_summary.items()},
            "probe_band": probe_band,
            "late_family": {
                "pca": {key: value for key, value in late_family["pca"].items()},
                "mean_vector": mean_metric,
                "random": {key: value for key, value in late_family["random"].items()},
            },
            "mechanism": {
                "intrinsic_dimension": intrinsic,
                "whole_residual": mechanism_whole,
                "rank_rows": rank_rows,
                "head_concentration": concentration,
                "head_rows": concentration_df.to_dict(orient="records"),
                "saturation_rank": saturation_rank,
            },
            "cross_task_transfer": {
                "ruleswitch_rank2_to_task": rs_to_task,
                "task_basis_type": task_basis_type,
                "task_basis_to_ruleswitch": task_to_rs,
            },
        }
        _write_seed_intermediates(
            output_dir=output_dir,
            task_name=task_name,
            seed=seed,
            split_meta=split_meta,
            baseline=per_seed[str(seed)]["baseline"],
            boundary_layer=boundary_layer,
            best_layer=best_layer,
            whole_sweep=sweep,
            probe_summary=probe_summary,
            probe_band=probe_band,
            late_family=per_seed[str(seed)]["late_family"],
            mechanism=per_seed[str(seed)]["mechanism"],
            transfer=per_seed[str(seed)]["cross_task_transfer"],
        )
        print(
            f"[stage-c] {task_name}: seed {seed} complete boundary=L{boundary_layer} whole={float(mechanism_whole['flip_to_cf_rate']):.4f}",
            flush=True,
        )

    phase_a_lookup: dict[int, dict[int, dict[str, Any]]] = {}
    for seed_payload_key, seed_payload in per_seed.items():
        phase_a_lookup[int(seed_payload_key)] = {int(layer): metrics for layer, metrics in seed_payload["whole_sweep"].items()}
    aggregate_phase_a = {
        f"layer_{layer}": aggregate_seed_metrics(
            {seed: layer_metrics[layer] for seed, layer_metrics in phase_a_lookup.items()},
            n_boot=bootstrap_samples,
            seed=20260418,
        )
        for layer in boundary_layers
    }
    boundary_values = [int(payload["boundary_layer"]) for payload in per_seed.values()]
    boundary_mode = Counter(boundary_values).most_common(1)[0][0] if boundary_values else None
    whole_boundary_values = [float(payload["mechanism"]["whole_residual"]["flip_to_cf_rate"]) for payload in per_seed.values()]
    readout_band_flags = [bool(payload["probe_band"]["has_readout_causal_band"]) for payload in per_seed.values()]
    readout_band_rate = float(np.mean(readout_band_flags)) if readout_band_flags else 0.0

    concentration_by_seed = {row["seed"]: row for row in concentration_rows}
    intrinsic_by_seed = {row["seed"]: row for row in intrinsic_rows}
    aggregate_ranks = _aggregate_rank_metrics(mechanism_rank_seed_metrics, n_boot=bootstrap_samples)
    concentration_summary = {
        "top1_share_wr": _aggregate_scalar_with_bootstrap([row["top1_share_wr"] for row in concentration_rows], n_boot=bootstrap_samples, seed=20260418),
        "top3_share_wr": _aggregate_scalar_with_bootstrap([row["top3_share_wr"] for row in concentration_rows], n_boot=bootstrap_samples, seed=20260418),
        "top5_share_wr": _aggregate_scalar_with_bootstrap([row["top5_share_wr"] for row in concentration_rows], n_boot=bootstrap_samples, seed=20260418),
        "mode_top_head_idx": Counter([int(row["top_head_idx"]) for row in concentration_rows if row["top_head_idx"] is not None]).most_common(1)[0][0] if concentration_rows else None,
    }
    intrinsic_summary = {
        "two_nn": _aggregate_scalar_with_bootstrap([row["two_nn_mean"] for row in intrinsic_rows], n_boot=bootstrap_samples, seed=20260418),
        "participation_ratio": _aggregate_scalar_with_bootstrap([row["participation_ratio"] for row in intrinsic_rows], n_boot=bootstrap_samples, seed=20260418),
        "pca_rank_90": _aggregate_scalar_with_bootstrap([row["pca_rank_90"] for row in intrinsic_rows], n_boot=bootstrap_samples, seed=20260418),
        "pca_rank_95": _aggregate_scalar_with_bootstrap([row["pca_rank_95"] for row in intrinsic_rows], n_boot=bootstrap_samples, seed=20260418),
    }
    saturation_mode = Counter(saturation_per_seed).most_common(1)[0][0] if saturation_per_seed else None
    best_linear = 0.0
    if aggregate_ranks:
        best_linear = max(float(metrics["pooled_flip_rate"]) for metrics in aggregate_ranks.values())
    taxonomy_row = {
        "top1_share_wr": float(concentration_summary["top1_share_wr"]["mean"]),
        "sat_rank": int(saturation_mode) if saturation_mode is not None else 0,
        "two_nn_mean": float(intrinsic_summary["two_nn"]["mean"]),
    }
    raw_stageb2_label = _taxonomy_label(taxonomy_row)
    stagec_taxonomy = _stagec_taxonomy(
        raw_stageb2_label=raw_stageb2_label,
        whole_residual=float(np.mean(whole_boundary_values)) if whole_boundary_values else 0.0,
        best_linear=best_linear,
        top1_share_wr=float(concentration_summary["top1_share_wr"]["mean"]),
        sat_rank=int(saturation_mode) if saturation_mode is not None else None,
        two_nn_mean=float(intrinsic_summary["two_nn"]["mean"]),
    )

    transfer_summary = {}
    for direction in {row["direction"] for row in transfer_rows}:
        values = [float(row["flip_to_cf_rate"]) for row in transfer_rows if row["direction"] == direction]
        transfer_summary[direction] = _mean_boot(values, n_boot=bootstrap_samples, seed=20260418)

    summary = {
        "aggregate": {
            "boundary_layer_mode": boundary_mode,
            "boundary_layer_values": boundary_values,
            "whole_residual_flip_mean": float(np.mean(whole_boundary_values)) if whole_boundary_values else 0.0,
            "whole_residual_flip_bootstrap95": bootstrap_confidence_interval(np.asarray(whole_boundary_values), n_boot=bootstrap_samples, seed=20260418) if whole_boundary_values else {"mean": 0.0, "low": 0.0, "high": 0.0},
            "readout_causal_band_rate": readout_band_rate,
            "outcome": _classify_task_outcome(
                boundary_layer_mode=boundary_mode,
                whole_boundary_mean=float(np.mean(whole_boundary_values)) if whole_boundary_values else 0.0,
                readout_band_rate=readout_band_rate,
            ),
        },
        "phase_a": aggregate_phase_a,
        "mechanism_classification": {
            "rank_sweep": aggregate_ranks,
            "head_concentration": concentration_summary,
            "intrinsic_dimension": intrinsic_summary,
            "saturation_rank_mode": int(saturation_mode) if saturation_mode is not None else None,
            "raw_stageb2_taxonomy": raw_stageb2_label,
            "stagec_taxonomy": stagec_taxonomy,
            "comparison_to_ruleswitch_baseline": {
                "ruleswitch_rank2": RULESWITCH_BASELINE["rank_2"],
                "task_rank2_mean": float(aggregate_ranks.get("rank_2", {}).get("pooled_flip_rate", 0.0)),
                "ruleswitch_top1_share": RULESWITCH_BASELINE["top1"],
                "task_top1_share_mean": float(concentration_summary["top1_share_wr"]["mean"]),
                "ruleswitch_top3_share": RULESWITCH_BASELINE["top3"],
                "task_top3_share_mean": float(concentration_summary["top3_share_wr"]["mean"]),
            },
        },
        "cross_task_transfer": transfer_summary,
        "per_seed": per_seed,
    }

    save_json(output_dir / "phase_a_rows.json", phase_a_rows)
    save_json(output_dir / "phase_b_rows.json", phase_b_rows)
    save_json(output_dir / "late_family_rows.json", late_family_rows)
    save_json(output_dir / "transfer_rows.json", transfer_rows)
    return summary


def _run_task(
    *,
    task_name: str,
    model,
    tokenizer,
    task_output_dir: Path,
    gate_seed: int,
    pilot_samples: int,
    train_samples: int,
    test_samples: int,
    batch_size: int,
    seeds: list[int],
    boundary_layers: list[int],
    probe_layers: list[int],
    sweep_ranks: list[int],
    mechanism_ranks: list[int],
    bootstrap_samples: int,
    ruleswitch_cache: dict[int, dict[str, Any]],
    reuse_audit_gates_timestamp: str | None,
    output_root: Path,
) -> dict[str, Any]:
    generator, evaluate = _load_modules(task_name)
    summary: dict[str, Any] = {
        "task_name": task_name,
        "timestamp": task_output_dir.name,
        "git_commit": get_git_commit(REPO_ROOT),
        "surface_protocol": {
            "prompt_variant": "output",
            "template_variant": "t1_current",
            "answer_marker": "Output:",
            "switch_marker": "Active rule: Rule 2",
        },
    }

    summary["provenance"] = {
        "full_sweep_source": "direct_3seed_full_grid_rerun",
        "audit_source": None,
        "gate_source": None,
        "layer_grid": boundary_layers,
        "probe_layers": probe_layers,
        "sweep_ranks": sweep_ranks,
        "mechanism_ranks": mechanism_ranks,
        "seed_list": seeds,
        "train_samples": int(train_samples),
        "test_samples": int(test_samples),
    }

    if reuse_audit_gates_timestamp:
        prior_summary = _load_prior_stagec_summary(
            output_root=output_root,
            task_name=task_name,
            timestamp=reuse_audit_gates_timestamp,
        )
        summary["audit"] = prior_summary["audit"]
        summary["gate1"] = prior_summary["gate1"]
        summary["gate2"] = prior_summary["gate2"]
        summary["provenance"]["audit_source"] = str(output_root / task_name / reuse_audit_gates_timestamp / "summary.json")
        summary["provenance"]["gate_source"] = str(output_root / task_name / reuse_audit_gates_timestamp / "summary.json")
        if not summary["audit"].get("passed", False):
            raise ValueError(f"Prior audit for {task_name} did not pass; refusing reuse")
        if not summary["gate1"].get("passed", False):
            raise ValueError(f"Prior Gate 1 for {task_name} did not pass; refusing reuse")
        if not summary["gate2"].get("passed", False):
            raise ValueError(f"Prior Gate 2 for {task_name} did not pass; refusing reuse")
    else:
        audit = _run_tokenizer_audit(generator, tokenizer, pilot_samples=pilot_samples, seed=gate_seed)
        summary["audit"] = audit
        summary["provenance"]["audit_source"] = "direct_tokenizer_audit_rerun"
        if not audit["passed"]:
            summary["status"] = "tokenizer_audit_failed"
            save_json(task_output_dir / "summary.json", summary)
            return summary

        train_gate, test_gate, split_meta = _generate_support_aware_split(
            generator=generator,
            train_total_samples=train_samples,
            test_samples=test_samples,
            split_seed=gate_seed,
            prompt_variant="output",
            template_variant="t1_current",
        )
        gate_one = _gate_one(
            model,
            tokenizer,
            test_gate,
            batch_size=batch_size,
            evaluate_batch=evaluate.evaluate_batch,
            parse_fn=evaluate.parse_answer,
        )
        summary["gate1"] = {
            "passed": gate_one["passed"],
            "base_exact_match": gate_one["base_exact_match"],
            "cf_exact_match": gate_one["cf_exact_match"],
            "split_meta": split_meta,
        }
        summary["provenance"]["gate_source"] = "direct_behavioral_gate_rerun"
        if not gate_one["passed"]:
            summary["status"] = "competence_failure"
            save_json(task_output_dir / "summary.json", summary)
            return summary

        gate_two = _gate_two(gate_one)
        summary["gate2"] = gate_two
        if not gate_two["passed"]:
            summary["status"] = "committed_output_failure"
            save_json(task_output_dir / "summary.json", summary)
            return summary

    full_sweep = _run_task_full_sweep(
        task_name=task_name,
        generator=generator,
        evaluate=evaluate,
        model=model,
        tokenizer=tokenizer,
        output_dir=task_output_dir,
        seeds=seeds,
        train_samples=train_samples,
        test_samples=test_samples,
        batch_size=batch_size,
        boundary_layers=boundary_layers,
        probe_layers=probe_layers,
        sweep_ranks=sweep_ranks,
        mechanism_ranks=mechanism_ranks,
        bootstrap_samples=bootstrap_samples,
        ruleswitch_cache=ruleswitch_cache,
    )
    summary["full_sweep"] = full_sweep
    summary["status"] = full_sweep["aggregate"]["outcome"]
    save_json(task_output_dir / "summary.json", summary)
    print(f"[stage-c] {task_name}: summary written to {task_output_dir / 'summary.json'}", flush=True)
    return summary


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)

    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    seeds = parse_int_list(args.seed_list)
    boundary_layers = parse_int_list(args.boundary_layers)
    probe_layers = parse_int_list(args.probe_layers)
    sweep_ranks = parse_int_list(args.sweep_ranks)
    mechanism_ranks = parse_int_list(args.mechanism_ranks)
    timestamp = args.timestamp or time.strftime("%Y%m%d_%H%M%S")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    model, tokenizer, _ = load_model_from_config(args.model_config)
    ruleswitch_cache: dict[int, dict[str, Any]] = {}
    try:
        task_summaries = {}
        for task_name in tasks:
            task_output_dir = _build_output_dirs(output_root, task_name, timestamp)
            task_summaries[task_name] = _run_task(
                task_name=task_name,
                model=model,
                tokenizer=tokenizer,
                task_output_dir=task_output_dir,
                gate_seed=args.gate_seed,
                pilot_samples=args.pilot_samples,
                train_samples=args.train_samples,
                test_samples=args.test_samples,
                batch_size=args.batch_size,
                seeds=seeds,
                boundary_layers=boundary_layers,
                probe_layers=probe_layers,
                sweep_ranks=sweep_ranks,
                mechanism_ranks=mechanism_ranks,
                bootstrap_samples=args.bootstrap_samples,
                ruleswitch_cache=ruleswitch_cache,
                reuse_audit_gates_timestamp=args.reuse_audit_gates_timestamp,
                output_root=output_root,
            )

        stage_summary = {
            "script": "run_control_state_extension.py",
            "git_commit": get_git_commit(REPO_ROOT),
            "config": {
                "model_config": args.model_config,
                "tasks": tasks,
                "seed_list": seeds,
                "gate_seed": args.gate_seed,
                "pilot_samples": args.pilot_samples,
                "train_samples": args.train_samples,
                "test_samples": args.test_samples,
                "probe_layers": probe_layers,
                "boundary_layers": boundary_layers,
            },
            "tasks": task_summaries,
            "overall": {
                "mainline_positive": [name for name, payload in task_summaries.items() if payload["status"] == "mainline_positive"],
                "early_boundary_positive": [name for name, payload in task_summaries.items() if payload["status"] == "early_boundary_positive"],
                "failed_gate": [
                    name
                    for name, payload in task_summaries.items()
                    if payload["status"] in {"tokenizer_audit_failed", "competence_failure", "committed_output_failure"}
                ],
            },
        }
        save_json(output_root / f"stage_c_summary_{timestamp}.json", stage_summary)
    finally:
        del model
        del tokenizer


if __name__ == "__main__":
    main()