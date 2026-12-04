"""Expand wide-CI task sweeps from n=90 to n=500."""

from __future__ import annotations

import argparse
import gc
import importlib
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch

from scripts.experiment_runner_utils import (
    DEFAULT_PHASE_A_LAYERS,
    DEFAULT_SEEDS,
    add_wilson,
    get_git_commit,
    parse_int_list,
    parse_str_list,
    prepare_output_dir,
    save_json,
    strip_sample_records,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    compute_gold_token_ids,
    generate_baseline_outputs,
    run_answer_onset_window_patching,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_TASKS = ["v2.3", "arith_op_switch", "operator_switch"]
DEFAULT_OUTPUT_ROOT = "runs/high_power_task_sweeps"

TASK_SPECS = {
    "v2.3": {
        "canonical_task": "v2.3",
        "display_name": "v2.3",
        "generator_module": "src.datasets.ruleswitch.generator",
        "evaluate_module": "src.datasets.ruleswitch.evaluate",
        "split_kwargs": {"task_version": "v2.3", "prompt_variant": "output", "template_variant": "t1_current"},
    },
    "arith_op_switch": {
        "canonical_task": "arith_op_switch",
        "display_name": "arith_op_switch",
        "generator_module": "src.datasets.arith_op_switch.generator",
        "evaluate_module": "src.datasets.arith_op_switch.evaluate",
        "split_kwargs": {},
    },
    "operator_switch": {
        "canonical_task": "arith_op_switch",
        "display_name": "operator_switch",
        "generator_module": "src.datasets.arith_op_switch.generator",
        "evaluate_module": "src.datasets.arith_op_switch.evaluate",
        "split_kwargs": {},
        "alias_note": "Alias of arith_op_switch in the task-generality naming scheme.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run n=500 expansion for wide-CI supplement tasks")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--phase-a-layers", default=",".join(str(layer) for layer in DEFAULT_PHASE_A_LAYERS))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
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


def _resolve_task_modules(task_name: str):
    spec = TASK_SPECS[task_name]
    generator = importlib.import_module(spec["generator_module"])
    evaluate = importlib.import_module(spec["evaluate_module"])
    return spec, generator, evaluate


def _task_valid_symbols(task_name: str, generator, dataset: list[dict[str, Any]]) -> set[str] | None:
    if task_name == "v2.3":
        return set(generator.get_task_valid_output_symbols("v2.3"))
    for sample in dataset:
        symbols = sample.get("valid_output_symbols")
        if symbols:
            return set(symbols)
    return None


def _build_split(
    task_name: str,
    *,
    seed: int,
    train_samples: int,
    test_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    spec, generator, _evaluate = _resolve_task_modules(task_name)
    train_data, test_data, split_meta = generator.generate_disjoint_random_train_test(
        train_total_samples=train_samples,
        test_samples=test_samples,
        split_seed=seed,
        **spec["split_kwargs"],
    )
    split_meta["task_name"] = task_name
    return train_data, test_data, split_meta


def _aggregate_layer_rows(
    rows: list[dict[str, Any]],
    *,
    phase_a_layers: list[int],
    bootstrap_samples: int,
) -> dict[str, Any]:
    aggregate = {}
    for layer_idx in phase_a_layers:
        layer_rows = [row for row in rows if int(row["layer"]) == layer_idx]
        pooled_flip_count = int(sum(int(row["flip_count"]) for row in layer_rows))
        pooled_n_total = int(sum(int(row["n_total"]) for row in layer_rows))
        pooled_rate = float(pooled_flip_count / pooled_n_total) if pooled_n_total > 0 else 0.0
        pooled_low, pooled_high = wilson_score_interval(pooled_flip_count, pooled_n_total)
        seed_rates = np.asarray([float(row["flip_to_cf_rate"]) for row in layer_rows], dtype=np.float64)
        aggregate[str(layer_idx)] = {
            "pooled_flip_rate": pooled_rate,
            "pooled_flip_count": pooled_flip_count,
            "pooled_n_total": pooled_n_total,
            "pooled_wilson95_low": float(pooled_low),
            "pooled_wilson95_high": float(pooled_high),
            "seed_mean_flip_rate": float(np.mean(seed_rates)) if seed_rates.size else 0.0,
            "seed_bootstrap95": bootstrap_confidence_interval(seed_rates, n_boot=bootstrap_samples, seed=layer_idx),
            "per_seed_rows": layer_rows,
        }
    return aggregate


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = prepare_output_dir(output_root=args.output_root, output_dir=args.output_dir)
    save_json(output_dir / "args.json", vars(args))

    phase_a_layers = parse_int_list(args.phase_a_layers)
    requested_tasks = parse_str_list(args.tasks)
    seeds = parse_int_list(args.seed_list)

    canonical_requested: dict[str, list[str]] = {}
    for requested_task in requested_tasks:
        canonical_requested.setdefault(TASK_SPECS[requested_task]["canonical_task"], []).append(requested_task)

    model = None
    tokenizer = None
    try:
        model, tokenizer, _config = load_model_from_config(args.model_config)

        canonical_summaries: dict[str, dict[str, Any]] = {}
        requested_task_rows: list[dict[str, Any]] = []

        for canonical_task, aliases in canonical_requested.items():
            task_output_dir = output_dir / canonical_task
            task_output_dir.mkdir(parents=True, exist_ok=True)

            spec, generator, evaluate = _resolve_task_modules(canonical_task)
            valid_task_name = aliases[0]
            phase_a_rows: list[dict[str, Any]] = []
            per_seed: dict[str, Any] = {}

            for seed in seeds:
                seed_dir = task_output_dir / f"seed_{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)

                train_data, test_data, split_meta = _build_split(
                    canonical_task,
                    seed=seed,
                    train_samples=args.train_samples,
                    test_samples=args.test_samples,
                )

                valid_symbols = _task_valid_symbols(canonical_task, generator, test_data)
                base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
                cf_outputs = generate_baseline_outputs(
                    model,
                    tokenizer,
                    test_data,
                    prompt_key="cf_prompt",
                    batch_size=args.batch_size,
                )
                base_eval = evaluate.evaluate_batch(
                    base_outputs,
                    [sample["gold_answer"] for sample in test_data],
                    valid_symbols=valid_symbols,
                )
                cf_eval = evaluate.evaluate_batch(
                    cf_outputs,
                    [sample["cf_answer"] for sample in test_data],
                    valid_symbols=valid_symbols,
                )
                gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
                gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

                seed_phase_a = {}
                for layer_idx in phase_a_layers:
                    cf_sequences = cache_sequence_activations(
                        model,
                        tokenizer,
                        test_data,
                        layer_idx=layer_idx,
                        hook_point="resid_post",
                        prompt_key="cf_prompt",
                        desc=f"{canonical_task} seed {seed} n500 cache L{layer_idx}",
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
                    metrics = add_wilson(metrics)
                    clean_metrics = strip_sample_records(metrics)
                    seed_phase_a[str(layer_idx)] = clean_metrics
                    phase_a_rows.append(
                        {
                            "task": canonical_task,
                            "seed": int(seed),
                            "layer": int(layer_idx),
                            "flip_to_cf_rate": float(clean_metrics["flip_to_cf_rate"]),
                            "flip_count": int(clean_metrics["flip_count"]),
                            "n_total": int(clean_metrics["n_total"]),
                            "wilson95_low": float(clean_metrics["wilson95_low"]),
                            "wilson95_high": float(clean_metrics["wilson95_high"]),
                        }
                    )
                    del cf_sequences
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                seed_summary = {
                    "task": canonical_task,
                    "seed": int(seed),
                    "split_meta": split_meta,
                    "baseline": {
                        "base_exact_match": float(base_eval["exact_match"]),
                        "cf_exact_match": float(cf_eval["exact_match"]),
                    },
                    "phase_a": seed_phase_a,
                }
                per_seed[str(seed)] = seed_summary
                save_json(seed_dir / "summary.json", seed_summary)

            phase_a_df = pd.DataFrame(phase_a_rows).sort_values(["seed", "layer"])
            phase_a_df.to_csv(task_output_dir / "phase_a_rows.csv", index=False)

            canonical_summary = {
                "task": canonical_task,
                "task_display_names": aliases,
                "model_config": args.model_config,
                "phase_a_layers": phase_a_layers,
                "seed_list": seeds,
                "config": {
                    "train_samples": int(args.train_samples),
                    "test_samples": int(args.test_samples),
                    "batch_size": int(args.batch_size),
                    "git_commit": get_git_commit(repo_root),
                },
                "aggregate": {
                    "phase_a": _aggregate_layer_rows(
                        phase_a_rows,
                        phase_a_layers=phase_a_layers,
                        bootstrap_samples=args.bootstrap_samples,
                    ),
                },
                "per_seed": per_seed,
                "artifacts": {
                    "phase_a_rows": str(task_output_dir / "phase_a_rows.csv"),
                },
            }
            canonical_summaries[canonical_task] = canonical_summary
            save_json(task_output_dir / "summary.json", canonical_summary)

            for requested_task in aliases:
                for layer_idx in phase_a_layers:
                    aggregate_row = canonical_summary["aggregate"]["phase_a"][str(layer_idx)]
                    requested_task_rows.append(
                        {
                            "requested_task": requested_task,
                            "canonical_task": canonical_task,
                            "layer": int(layer_idx),
                            "pooled_flip_rate": float(aggregate_row["pooled_flip_rate"]),
                            "pooled_flip_count": int(aggregate_row["pooled_flip_count"]),
                            "pooled_n_total": int(aggregate_row["pooled_n_total"]),
                            "pooled_wilson95_low": float(aggregate_row["pooled_wilson95_low"]),
                            "pooled_wilson95_high": float(aggregate_row["pooled_wilson95_high"]),
                        }
                    )

        requested_df = pd.DataFrame(requested_task_rows).sort_values(["requested_task", "layer"])
        requested_df.to_csv(output_dir / "requested_task_phase_a_aggregate.csv", index=False)

        top_level_summary = {
            "config": {
                "model_config": args.model_config,
                "requested_tasks": requested_tasks,
                "seed_list": seeds,
                "phase_a_layers": phase_a_layers,
                "train_samples": int(args.train_samples),
                "test_samples": int(args.test_samples),
                "git_commit": get_git_commit(repo_root),
            },
            "canonical_tasks": canonical_summaries,
            "aliases": {
                task_name: {
                    "canonical_task": TASK_SPECS[task_name]["canonical_task"],
                    "display_name": TASK_SPECS[task_name]["display_name"],
                    "alias_note": TASK_SPECS[task_name].get("alias_note"),
                }
                for task_name in requested_tasks
            },
            "artifacts": {
                "requested_task_phase_a_aggregate": str(output_dir / "requested_task_phase_a_aggregate.csv"),
            },
        }
        save_json(output_dir / "summary.json", top_level_summary)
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
