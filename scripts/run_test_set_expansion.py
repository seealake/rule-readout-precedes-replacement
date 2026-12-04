"""Run the v2.2_4x4 n=500 confirmation bundle with power analysis.

This script runs two follow-up checks:

- D1: rerun the core 4B ruleswitch experiment on v2.2_4x4 with 500 test
  samples, including Phase A/B/C diagnostics.
- D2: estimate bootstrap power for the observed pre-boundary -> boundary jump
  at both n=90 and n=500.

It also passes baseline first-token log-probabilities into the intervention
summaries so the bundle includes KL / JS divergence diagnostics for the core
whole-residual and late-family interventions.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch

from scripts.run_task_generality_suite import (
    DEFAULT_BOUNDARY_LAYERS,
    DEFAULT_PROBE_LAYERS,
    DEFAULT_RANK_GRID,
    DEFAULT_SEEDS,
    _collect_probe_activations_multi_layer,
    _fit_binary_probe,
    _get_git_commit,
    _infer_family_type,
    _parse_int_list,
    _save_json,
    _split_exhaustive_support,
)
from src.datasets.ruleswitch import evaluate as ruleswitch_evaluate
from src.datasets.ruleswitch import generator as ruleswitch_generator
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_first_token_log_probs,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, bootstrap_power_analysis


DEFAULT_TASK_VERSION = "v2.2_4x4"
DEFAULT_OUTPUT_ROOT = "runs/test_set_expansion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the v2.2_4x4 n=500 confirmation bundle")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--task-version", default=DEFAULT_TASK_VERSION)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--boundary-layers", default=",".join(str(layer) for layer in DEFAULT_BOUNDARY_LAYERS))
    parser.add_argument("--probe-layers", default=",".join(str(layer) for layer in DEFAULT_PROBE_LAYERS))
    parser.add_argument("--rank-grid", default=",".join(str(rank) for rank in DEFAULT_RANK_GRID))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_samples = 128
    args.test_samples = 48
    args.batch_size = 2
    args.bootstrap_samples = 1000


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_split(
    *,
    task_version: str,
    split_seed: int,
    train_total_samples: int,
    test_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    exhaustive = ruleswitch_generator.generate_exhaustive_dataset(seed=split_seed, task_version=task_version)
    train_data, test_data, meta = _split_exhaustive_support(
        exhaustive,
        train_total_samples=train_total_samples,
        test_samples=test_samples,
        split_seed=split_seed,
        stable_key_fn=ruleswitch_generator.stable_sample_key,
    )
    meta["task_name"] = task_version
    return train_data, test_data, meta


def _flip_vector_from_records(records: list[dict[str, Any]]) -> np.ndarray:
    values = [
        1.0 if record.get("flip_to_cf", False) else 0.0
        for record in records
        if record.get("is_valid", False)
    ]
    return np.asarray(values, dtype=np.float64)


def _strip_sample_records(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "sample_records"}


def _pooled_metric(values: list[float], *, n_boot: int, seed: int) -> dict[str, Any]:
    return bootstrap_confidence_interval(np.asarray(values, dtype=np.float64), n_boot=n_boot, seed=seed)


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    boundary_layers = _parse_int_list(args.boundary_layers)
    probe_layers = _parse_int_list(args.probe_layers)
    rank_grid = _parse_int_list(args.rank_grid)
    seeds = _parse_int_list(args.seed_list)

    model = None
    tokenizer = None
    try:
        model, tokenizer, _config = load_model_from_config(args.model_config)

        phase_a_rows: list[dict[str, Any]] = []
        phase_b_rows: list[dict[str, Any]] = []
        phase_c_rows: list[dict[str, Any]] = []
        per_seed: dict[str, dict[str, Any]] = {}
        pooled_pre_boundary_flips: list[np.ndarray] = []
        pooled_boundary_flips: list[np.ndarray] = []

        for seed in seeds:
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            train_data, test_data, split_meta = _build_split(
                task_version=args.task_version,
                split_seed=seed,
                train_total_samples=args.train_samples,
                test_samples=args.test_samples,
            )

            base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            cf_outputs = generate_baseline_outputs(
                model,
                tokenizer,
                test_data,
                prompt_key="cf_prompt",
                batch_size=args.batch_size,
            )
            baseline_log_probs = collect_first_token_log_probs(model, tokenizer, test_data)

            valid_symbols = set(ruleswitch_generator.get_task_valid_output_symbols(args.task_version))
            base_eval = ruleswitch_evaluate.evaluate_batch(
                base_outputs,
                [sample["gold_answer"] for sample in test_data],
                valid_symbols=valid_symbols,
            )
            cf_eval = ruleswitch_evaluate.evaluate_batch(
                cf_outputs,
                [sample["cf_answer"] for sample in test_data],
                valid_symbols=valid_symbols,
            )

            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            seed_phase_a: dict[int, dict[str, Any]] = {}
            seed_phase_a_flips: dict[int, np.ndarray] = {}

            for layer_idx in boundary_layers:
                cf_sequences = cache_sequence_activations(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    prompt_key="cf_prompt",
                    desc=f"{args.task_version} seed {seed} phaseA cache L{layer_idx}",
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
                    return_records=True,
                    parse_fn=ruleswitch_evaluate.parse_answer,
                    token_position_fn=ruleswitch_generator.compute_token_positions,
                    baseline_log_probs=baseline_log_probs,
                )
                seed_phase_a_flips[layer_idx] = _flip_vector_from_records(metrics["sample_records"])
                clean_metrics = _strip_sample_records(metrics)
                seed_phase_a[layer_idx] = clean_metrics
                phase_a_rows.append(
                    {
                        "seed": int(seed),
                        "layer": int(layer_idx),
                        "flip_to_cf_rate": float(clean_metrics["flip_to_cf_rate"]),
                        "cf_preferred_rate": float(clean_metrics["cf_preferred_rate"]),
                        "mean_delta_logp": float(clean_metrics["mean_delta_logp"]),
                        "mean_kl_divergence": float(clean_metrics["mean_kl_divergence"]),
                        "mean_js_divergence": float(clean_metrics["mean_js_divergence"]),
                    }
                )

            best_layer = max(seed_phase_a, key=lambda layer_idx: seed_phase_a[layer_idx]["flip_to_cf_rate"])
            best_whole_rate = float(seed_phase_a[best_layer]["flip_to_cf_rate"])
            boundary_threshold = 0.75 * best_whole_rate
            boundary_layer = next(
                layer_idx for layer_idx in boundary_layers if seed_phase_a[layer_idx]["flip_to_cf_rate"] >= boundary_threshold
            )
            pre_boundary_layer = max((layer for layer in boundary_layers if layer < boundary_layer), default=boundary_layer)

            probe_train_base = _collect_probe_activations_multi_layer(
                model,
                tokenizer,
                train_data,
                probe_layers=probe_layers,
                prompt_key="prompt",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )
            probe_train_cf = _collect_probe_activations_multi_layer(
                model,
                tokenizer,
                train_data,
                probe_layers=probe_layers,
                prompt_key="cf_prompt",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )
            probe_test_base = _collect_probe_activations_multi_layer(
                model,
                tokenizer,
                test_data,
                probe_layers=probe_layers,
                prompt_key="prompt",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )
            probe_test_cf = _collect_probe_activations_multi_layer(
                model,
                tokenizer,
                test_data,
                probe_layers=probe_layers,
                prompt_key="cf_prompt",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )

            probe_summary: dict[int, dict[str, Any]] = {}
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
                        "seed": int(seed),
                        "layer": int(layer_idx),
                        "train_acc": float(probe["train_acc"]),
                        "test_acc": float(probe["test_acc"]),
                        "chance": float(probe["chance"]),
                    }
                )

            train_base_boundary, train_cf_boundary = collect_paired_token_activations(
                model,
                tokenizer,
                train_data,
                layer_idx=boundary_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"{args.task_version} seed {seed} rank train",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )
            test_base_boundary, test_cf_boundary = collect_paired_token_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=boundary_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"{args.task_version} seed {seed} rank test",
                token_position_fn=ruleswitch_generator.compute_token_positions,
            )
            test_true_diff = test_cf_boundary - test_base_boundary
            pca_info = compute_pca_basis(train_base_boundary, train_cf_boundary, rank=max(rank_grid))

            rank_results: dict[int, dict[str, Any]] = {}
            for rank in rank_grid:
                projected = ((test_true_diff @ pca_info["Vt"][:rank].T) @ pca_info["Vt"][:rank]).astype(np.float32)
                metrics = run_answer_onset_delta_intervention(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=boundary_layer,
                    hook_point="resid_post",
                    deltas=projected,
                    baseline_outputs=base_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                    parse_fn=ruleswitch_evaluate.parse_answer,
                    token_position_fn=ruleswitch_generator.compute_token_positions,
                    baseline_log_probs=baseline_log_probs,
                )
                rank_results[rank] = metrics
                phase_c_rows.append(
                    {
                        "seed": int(seed),
                        "rank": int(rank),
                        "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                        "mean_kl_divergence": float(metrics["mean_kl_divergence"]),
                        "mean_js_divergence": float(metrics["mean_js_divergence"]),
                    }
                )

            mean_vector = np.mean(train_cf_boundary - train_base_boundary, axis=0).astype(np.float32)
            mean_vector_metrics = run_answer_onset_delta_intervention(
                model,
                tokenizer,
                test_data,
                layer_idx=boundary_layer,
                hook_point="resid_post",
                deltas=np.repeat(mean_vector[None, :], len(test_data), axis=0),
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                parse_fn=ruleswitch_evaluate.parse_answer,
                token_position_fn=ruleswitch_generator.compute_token_positions,
                baseline_log_probs=baseline_log_probs,
            )

            rank_rates = {rank: float(metrics["flip_to_cf_rate"]) for rank, metrics in rank_results.items()}
            family_type = _infer_family_type(
                whole_rate=best_whole_rate,
                mean_vector_rate=float(mean_vector_metrics["flip_to_cf_rate"]),
                rank_rates=rank_rates,
            )
            earliest_readable_pre_boundary_layer = next(
                (
                    layer
                    for layer in probe_layers
                    if layer < boundary_layer and float(probe_summary[layer]["test_acc"]) >= 0.75
                ),
                None,
            )
            probe_at_boundary_minus_2_layer = max(
                [layer for layer in probe_layers if layer <= boundary_layer - 2],
                default=min(probe_layers),
            )
            probe_at_boundary_minus_2 = float(probe_summary[probe_at_boundary_minus_2_layer]["test_acc"])
            max_pre_boundary_flip = max(
                (
                    float(seed_phase_a[layer]["flip_to_cf_rate"])
                    for layer in boundary_layers
                    if layer < boundary_layer
                ),
                default=0.0,
            )
            dissociation_confirmed = bool(
                earliest_readable_pre_boundary_layer is not None and max_pre_boundary_flip <= 0.10
            )

            pre_boundary_flips = seed_phase_a_flips[pre_boundary_layer]
            boundary_flips = seed_phase_a_flips[boundary_layer]
            pooled_pre_boundary_flips.append(pre_boundary_flips)
            pooled_boundary_flips.append(boundary_flips)
            power_analysis = bootstrap_power_analysis(
                pre_boundary_flips,
                boundary_flips,
                sample_size=[90, args.test_samples],
                paired=True,
                n_boot=args.bootstrap_samples,
                seed=seed + 7000,
            )

            seed_summary = {
                "split_meta": split_meta,
                "baseline": {
                    "base_exact_match": float(base_eval["exact_match"]),
                    "cf_exact_match": float(cf_eval["exact_match"]),
                },
                "boundary_layer": int(boundary_layer),
                "pre_boundary_layer": int(pre_boundary_layer),
                "best_layer": int(best_layer),
                "whole_residual_at_boundary": seed_phase_a[boundary_layer],
                "whole_residual_pre_boundary": seed_phase_a[pre_boundary_layer],
                "phase_a": {str(layer): metrics for layer, metrics in seed_phase_a.items()},
                "probe_summary": {str(layer): probe for layer, probe in probe_summary.items()},
                "rank_results": {f"rank_{rank}": metrics for rank, metrics in rank_results.items()},
                "mean_vector": mean_vector_metrics,
                "family_type": family_type,
                "probe_at_boundary_minus_2_layer": int(probe_at_boundary_minus_2_layer),
                "probe_at_boundary_minus_2": probe_at_boundary_minus_2,
                "earliest_readable_pre_boundary_layer": earliest_readable_pre_boundary_layer,
                "max_pre_boundary_flip": max_pre_boundary_flip,
                "dissociation_confirmed": dissociation_confirmed,
                "power_analysis": power_analysis,
            }
            per_seed[str(seed)] = seed_summary
            _save_json(seed_dir / "summary.json", seed_summary)

        phase_a_df = pd.DataFrame(phase_a_rows)
        phase_b_df = pd.DataFrame(phase_b_rows)
        phase_c_df = pd.DataFrame(phase_c_rows)
        phase_a_df.to_csv(output_dir / "phase_a_rows.csv", index=False)
        phase_b_df.to_csv(output_dir / "phase_b_rows.csv", index=False)
        phase_c_df.to_csv(output_dir / "phase_c_rows.csv", index=False)

        boundary_values = [int(per_seed[str(seed)]["boundary_layer"]) for seed in seeds]
        pre_boundary_values = [int(per_seed[str(seed)]["pre_boundary_layer"]) for seed in seeds]
        whole_rates = [float(per_seed[str(seed)]["whole_residual_at_boundary"]["flip_to_cf_rate"]) for seed in seeds]
        pre_boundary_rates = [float(per_seed[str(seed)]["whole_residual_pre_boundary"]["flip_to_cf_rate"]) for seed in seeds]
        rank2_rates = [
            float(per_seed[str(seed)]["rank_results"]["rank_2"]["flip_to_cf_rate"])
            for seed in seeds
            if "rank_2" in per_seed[str(seed)]["rank_results"]
        ]
        mean_vector_rates = [float(per_seed[str(seed)]["mean_vector"]["flip_to_cf_rate"]) for seed in seeds]
        probe_at_b_minus_2 = [float(per_seed[str(seed)]["probe_at_boundary_minus_2"]) for seed in seeds]
        dissociation_flags = [bool(per_seed[str(seed)]["dissociation_confirmed"]) for seed in seeds]
        family_types = [per_seed[str(seed)]["family_type"] for seed in seeds]

        family_type = max(set(family_types), key=family_types.count)
        pooled_pre = np.concatenate(pooled_pre_boundary_flips, axis=0)
        pooled_boundary = np.concatenate(pooled_boundary_flips, axis=0)
        aggregate_power = bootstrap_power_analysis(
            pooled_pre,
            pooled_boundary,
            sample_size=[90, args.test_samples],
            paired=True,
            n_boot=args.bootstrap_samples,
            seed=9101,
        )

        summary = {
            "task": args.task_version,
            "task_type": "symbol_map_switch",
            "model_config": args.model_config,
            "seed_list": seeds,
            "boundary_layers": boundary_layers,
            "probe_layers": probe_layers,
            "rank_grid": rank_grid,
            "baseline": {
                "mean_base_exact_match": float(np.mean([per_seed[str(seed)]["baseline"]["base_exact_match"] for seed in seeds])),
                "mean_cf_exact_match": float(np.mean([per_seed[str(seed)]["baseline"]["cf_exact_match"] for seed in seeds])),
            },
            "aggregate": {
                "boundary_layer_mean": float(np.mean(boundary_values)),
                "boundary_layer_mode": int(max(set(boundary_values), key=boundary_values.count)),
                "pre_boundary_layer_mode": int(max(set(pre_boundary_values), key=pre_boundary_values.count)),
                "whole_residual_flip_mean": float(np.mean(whole_rates)),
                "whole_residual_flip_bootstrap95": _pooled_metric(whole_rates, n_boot=args.bootstrap_samples, seed=17),
                "pre_boundary_flip_mean": float(np.mean(pre_boundary_rates)),
                "pre_boundary_flip_bootstrap95": _pooled_metric(pre_boundary_rates, n_boot=args.bootstrap_samples, seed=19),
                "rank2_flip_mean": float(np.mean(rank2_rates)) if rank2_rates else 0.0,
                "mean_vector_flip_mean": float(np.mean(mean_vector_rates)),
                "probe_at_boundary_minus_2_mean": float(np.mean(probe_at_b_minus_2)),
                "dissociation_rate": float(np.mean(dissociation_flags)),
                "late_family_type": family_type,
                "whole_residual_kl_mean": float(np.mean([per_seed[str(seed)]["whole_residual_at_boundary"]["mean_kl_divergence"] for seed in seeds])),
                "whole_residual_js_mean": float(np.mean([per_seed[str(seed)]["whole_residual_at_boundary"]["mean_js_divergence"] for seed in seeds])),
                "pre_boundary_kl_mean": float(np.mean([per_seed[str(seed)]["whole_residual_pre_boundary"]["mean_kl_divergence"] for seed in seeds])),
                "pre_boundary_js_mean": float(np.mean([per_seed[str(seed)]["whole_residual_pre_boundary"]["mean_js_divergence"] for seed in seeds])),
                "rank2_kl_mean": float(np.mean([per_seed[str(seed)]["rank_results"]["rank_2"]["mean_kl_divergence"] for seed in seeds])),
                "rank2_js_mean": float(np.mean([per_seed[str(seed)]["rank_results"]["rank_2"]["mean_js_divergence"] for seed in seeds])),
            },
            "power_analysis": {
                "pooled_pre_boundary_layer_mode": int(max(set(pre_boundary_values), key=pre_boundary_values.count)),
                "pooled_boundary_layer_mode": int(max(set(boundary_values), key=boundary_values.count)),
                "pooled": aggregate_power,
                "per_seed": {str(seed): per_seed[str(seed)]["power_analysis"] for seed in seeds},
            },
            "per_seed": per_seed,
            "artifacts": {
                "phase_a_rows": str(output_dir / "phase_a_rows.csv"),
                "phase_b_rows": str(output_dir / "phase_b_rows.csv"),
                "phase_c_rows": str(output_dir / "phase_c_rows.csv"),
            },
            "git_commit": _get_git_commit(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_json(output_dir / "summary.json", summary)
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
