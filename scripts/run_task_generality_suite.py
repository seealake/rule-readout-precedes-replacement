"""Task-generality dissociation suite runner.

This runner combines:
1. Existing formal bundles that already establish boundary/readout/family facts
2. Fresh generic runs for tasks that still lack a dissociation bundle

The goal is to produce a single paper-facing diagnostics table with
comparable fields across tasks.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import subprocess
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.hf_wrapper import _get_layers, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_TASKS = [
    "v2.3",
    "v2.4",
    "v2.5",
    "sentiment_switch",
    "arith_op_switch",
    "ioi",
    "agree_disagree",
    "structswitch",
]
DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_BOUNDARY_LAYERS = [0, 4, 8, 12, 16, 18, 20, 22, 23, 24, 26, 29, 33]
DEFAULT_PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 26, 29, 33]
DEFAULT_RANK_GRID = [1, 2, 4, 8]

REFERENCE_BUNDLES = {
    "v2.3": {
        "summary": Path("results/task_family_v23/core_replication/v2.3/gemma3_4b_it/output/20260410_170237/summary.json"),
        "phase_b": Path("results/task_family_v23/core_replication/v2.3/gemma3_4b_it/output/20260410_170237/phase_b/phase_b_results.json"),
        "phase_c": Path("results/task_family_v23/core_replication/v2.3/gemma3_4b_it/output/20260410_170237/phase_c/phase_c_results.json"),
    },
    "ioi": {
        "summary": Path("results/ioi_boundary_test/formal_run/gemma3_4b_it/summary.json"),
        "label": "existing_formal_bundle",
    },
    "agree_disagree": {
        "step1": Path("results/steering_fragility_bridge_formal/20260412_064340/step1_layer_sweep/summary.json"),
        "step3": Path("results/steering_fragility_bridge_formal/20260412_064340/step3_wrong_direction/summary.json"),
        "step4": Path("results/steering_fragility_bridge_formal/20260412_064340/step4_readout_check/summary.json"),
        "step5": Path("results/steering_fragility_bridge_formal/20260412_064340/step5_summary/summary.json"),
        "label": "existing_formal_bundle",
    },
    "structswitch": {
        "summary": Path("results/structured_format_lifecycle/20260412_full/summary.json"),
        "phase_a": Path("results/structured_format_lifecycle/20260412_full/step1_phase_a/summary.json"),
        "label": "existing_formal_bundle",
    },
}

GENERIC_TASK_SPECS = {
    "v2.4": {
        "generator_module": "src.datasets.ruleswitch.generator",
        "evaluate_module": "src.datasets.ruleswitch.evaluate",
        "task_version": "v2.4",
        "task_type": "naturalistic_label_switch",
    },
    "v2.5": {
        "generator_module": "src.datasets.ruleswitch.generator",
        "evaluate_module": "src.datasets.ruleswitch.evaluate",
        "task_version": "v2.5",
        "task_type": "modified_arithmetic_switch",
    },
    "sentiment_switch": {
        "generator_module": "src.datasets.sentiment_switch.generator",
        "evaluate_module": "src.datasets.sentiment_switch.evaluate",
        "task_type": "sentiment_label_switch",
    },
    "arith_op_switch": {
        "generator_module": "src.datasets.arith_op_switch.generator",
        "evaluate_module": "src.datasets.arith_op_switch.evaluate",
        "task_type": "arithmetic_operator_switch",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the task-generality dissociation suite")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default="runs/task_generality_suite")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--boundary-layers", default=",".join(str(layer) for layer in DEFAULT_BOUNDARY_LAYERS))
    parser.add_argument("--probe-layers", default=",".join(str(layer) for layer in DEFAULT_PROBE_LAYERS))
    parser.add_argument("--rank-grid", default=",".join(str(rank) for rank in DEFAULT_RANK_GRID))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_samples = 128
    args.test_samples = 24
    args.batch_size = 2
    args.bootstrap_samples = 1000


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _parse_str_list(csv_text: str) -> list[str]:
    return [item.strip() for item in csv_text.split(",") if item.strip()]


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return result.stdout.strip()


def _fit_binary_probe(
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
) -> dict[str, Any]:
    x_train = np.concatenate([train_base, train_cf], axis=0)
    x_test = np.concatenate([test_base, test_cf], axis=0)
    y_train = np.concatenate([
        np.zeros(len(train_base), dtype=np.int64),
        np.ones(len(train_cf), dtype=np.int64),
    ])
    y_test = np.concatenate([
        np.zeros(len(test_base), dtype=np.int64),
        np.ones(len(test_cf), dtype=np.int64),
    ])
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, solver="lbfgs")),
    ])
    pipeline.fit(x_train, y_train)
    train_pred = pipeline.predict(x_train)
    test_pred = pipeline.predict(x_test)
    return {
        "train_acc": float(np.mean(train_pred == y_train)),
        "test_acc": float(np.mean(test_pred == y_test)),
        "chance": 0.5,
    }


def _collect_probe_activations_multi_layer(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    probe_layers: list[int],
    prompt_key: str,
    token_position_fn,
) -> dict[int, np.ndarray]:
    layers = _get_layers(model)
    collected = {layer_idx: [] for layer_idx in probe_layers}

    for sample in tqdm(dataset, desc=f"Probe acts {prompt_key}", leave=False):
        prompt = sample[prompt_key]
        token_positions = token_position_fn(prompt, tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            continue

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        if answer_pos >= input_ids.shape[1]:
            continue

        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer_idx in probe_layers:
            def _make_hook(idx: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[idx] = hidden[0, answer_pos].detach().cpu().float()
                return _hook
            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for handle in handles:
                handle.remove()

        for layer_idx in probe_layers:
            if layer_idx in captured:
                collected[layer_idx].append(captured[layer_idx].numpy())

    return {layer_idx: np.stack(chunks, axis=0) for layer_idx, chunks in collected.items() if chunks}


def _split_exhaustive_support(
    exhaustive: list[dict[str, Any]],
    *,
    train_total_samples: int,
    test_samples: int,
    split_seed: int,
    stable_key_fn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(split_seed)
    shuffled = exhaustive.copy()
    random_state = np.random.default_rng(split_seed + 17)
    order = random_state.permutation(len(shuffled))
    shuffled = [shuffled[int(index)] for index in order]

    support_size = len(shuffled)
    if support_size < 2:
        raise ValueError("Need at least two exhaustive support items for a disjoint split")

    if support_size <= test_samples:
        unique_test_count = max(1, support_size // 3)
    else:
        unique_test_count = test_samples
    unique_test_count = min(max(unique_test_count, 1), support_size - 1)

    test_pool = shuffled[:unique_test_count]
    train_pool = shuffled[unique_test_count:]
    if not train_pool:
        train_pool = shuffled[:-1]
        test_pool = [shuffled[-1]]

    train_data = []
    while len(train_data) < train_total_samples:
        indices = rng.integers(0, len(train_pool), size=min(len(train_pool), train_total_samples - len(train_data)))
        train_data.extend(copy.deepcopy(train_pool[int(index)]) for index in indices)

    test_data = []
    while len(test_data) < test_samples:
        indices = rng.integers(0, len(test_pool), size=min(len(test_pool), test_samples - len(test_data)))
        test_data.extend(copy.deepcopy(test_pool[int(index)]) for index in indices)

    train_keys = {stable_key_fn(sample) for sample in train_data}
    test_keys = {stable_key_fn(sample) for sample in test_data}
    meta = {
        "mode": "exhaustive_support_with_repeats" if (len(train_pool) < train_total_samples or len(test_pool) < test_samples) else "exhaustive_support",
        "support_size": support_size,
        "unique_train_support": len(train_pool),
        "unique_test_support": len(test_pool),
        "train_total_samples": len(train_data),
        "test_samples": len(test_data),
        "train_unique_samples": len(train_keys),
        "test_unique_samples": len(test_keys),
        "overlap_unique_samples": len(train_keys & test_keys),
        "split_seed": split_seed,
    }
    return train_data[:train_total_samples], test_data[:test_samples], meta


def _resolve_generic_task_modules(task_name: str):
    spec = GENERIC_TASK_SPECS[task_name]
    generator = importlib.import_module(spec["generator_module"])
    evaluate = importlib.import_module(spec["evaluate_module"])
    return spec, generator, evaluate


def _task_valid_symbols(dataset: list[dict[str, Any]]) -> set[str] | None:
    for sample in dataset:
        symbols = sample.get("valid_output_symbols")
        if symbols:
            return set(symbols)
    return None


def _build_generic_split(
    task_name: str,
    *,
    split_seed: int,
    train_total_samples: int,
    test_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    spec, generator, _evaluate = _resolve_generic_task_modules(task_name)

    if task_name in {"v2.4", "v2.5"}:
        exhaustive = generator.generate_exhaustive_dataset(seed=split_seed, task_version=spec["task_version"])
        stable_key_fn = generator.stable_sample_key
    else:
        exhaustive = generator.generate_exhaustive_dataset(seed=split_seed)
        stable_key_fn = generator.stable_sample_key

    train_data, test_data, meta = _split_exhaustive_support(
        exhaustive,
        train_total_samples=train_total_samples,
        test_samples=test_samples,
        split_seed=split_seed,
        stable_key_fn=stable_key_fn,
    )
    meta["task_name"] = task_name
    return train_data, test_data, meta


def _infer_family_type(
    *,
    whole_rate: float,
    mean_vector_rate: float,
    rank_rates: dict[int, float],
) -> str:
    if whole_rate <= 0:
        return "unresolved"

    rank2_rate = rank_rates.get(2, 0.0)
    best_rank_rate = max(rank_rates.values()) if rank_rates else 0.0

    if rank2_rate >= 0.70 * whole_rate and rank2_rate >= mean_vector_rate + 0.05:
        return "PCA-rank2"
    if mean_vector_rate >= 0.70 * whole_rate:
        return "mean-vector"
    if best_rank_rate >= 0.30 * whole_rate:
        return "weak-distributed"
    return "unresolved"


def _run_generic_task(
    *,
    task_name: str,
    model,
    tokenizer,
    args: argparse.Namespace,
    boundary_layers: list[int],
    probe_layers: list[int],
    rank_grid: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    spec, generator, evaluate = _resolve_generic_task_modules(task_name)
    parse_fn = evaluate.parse_answer
    evaluate_batch = evaluate.evaluate_batch
    token_position_fn = generator.compute_token_positions
    seeds = _parse_int_list(args.seed_list)

    phase_a_rows = []
    phase_b_rows = []
    phase_c_rows = []
    per_seed = {}

    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        train_data, test_data, split_meta = _build_generic_split(
            task_name,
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
        valid_symbols = _task_valid_symbols(test_data)
        base_eval = evaluate_batch(
            base_outputs,
            [sample["gold_answer"] for sample in test_data],
            valid_symbols=valid_symbols,
        )
        cf_eval = evaluate_batch(
            cf_outputs,
            [sample["cf_answer"] for sample in test_data],
            valid_symbols=valid_symbols,
        )

        gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
        gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

        seed_phase_a = {}
        for layer_idx in boundary_layers:
            cf_sequences = cache_sequence_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=layer_idx,
                hook_point="resid_post",
                prompt_key="cf_prompt",
                desc=f"{task_name} seed {seed} phaseA cache L{layer_idx}",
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
                parse_fn=parse_fn,
                token_position_fn=token_position_fn,
            )
            seed_phase_a[layer_idx] = metrics
            phase_a_rows.append(
                {
                    "task": task_name,
                    "seed": int(seed),
                    "layer": int(layer_idx),
                    "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                    "cf_preferred_rate": float(metrics["cf_preferred_rate"]),
                    "mean_delta_logp": float(metrics["mean_delta_logp"]),
                }
            )

        best_layer = max(seed_phase_a, key=lambda layer_idx: seed_phase_a[layer_idx]["flip_to_cf_rate"])
        best_whole_rate = float(seed_phase_a[best_layer]["flip_to_cf_rate"])
        boundary_threshold = 0.75 * best_whole_rate
        boundary_layer = next(
            layer_idx for layer_idx in boundary_layers if seed_phase_a[layer_idx]["flip_to_cf_rate"] >= boundary_threshold
        )

        probe_train_base = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            train_data,
            probe_layers=probe_layers,
            prompt_key="prompt",
            token_position_fn=token_position_fn,
        )
        probe_train_cf = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            train_data,
            probe_layers=probe_layers,
            prompt_key="cf_prompt",
            token_position_fn=token_position_fn,
        )
        probe_test_base = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            test_data,
            probe_layers=probe_layers,
            prompt_key="prompt",
            token_position_fn=token_position_fn,
        )
        probe_test_cf = _collect_probe_activations_multi_layer(
            model,
            tokenizer,
            test_data,
            probe_layers=probe_layers,
            prompt_key="cf_prompt",
            token_position_fn=token_position_fn,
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
            desc_prefix=f"{task_name} seed {seed} rank train",
            token_position_fn=token_position_fn,
        )
        test_base_boundary, test_cf_boundary = collect_paired_token_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=boundary_layer,
            hook_point="resid_post",
            position_key="answer_start",
            desc_prefix=f"{task_name} seed {seed} rank test",
            token_position_fn=token_position_fn,
        )
        test_true_diff = test_cf_boundary - test_base_boundary
        pca_info = compute_pca_basis(train_base_boundary, train_cf_boundary, rank=max(rank_grid))

        rank_results = {}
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
                parse_fn=parse_fn,
                token_position_fn=token_position_fn,
            )
            rank_results[rank] = metrics
            phase_c_rows.append(
                {
                    "task": task_name,
                    "seed": int(seed),
                    "rank": int(rank),
                    "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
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
            parse_fn=parse_fn,
            token_position_fn=token_position_fn,
        )

        rank_rates = {rank: float(metrics["flip_to_cf_rate"]) for rank, metrics in rank_results.items()}
        family_type = _infer_family_type(
            whole_rate=best_whole_rate,
            mean_vector_rate=float(mean_vector_metrics["flip_to_cf_rate"]),
            rank_rates=rank_rates,
        )
        pre_boundary_layers = [layer for layer in probe_layers if layer < boundary_layer]
        earliest_readable_pre_boundary_layer = next(
            (
                layer
                for layer in pre_boundary_layers
                if float(probe_summary[layer]["test_acc"]) >= 0.75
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
            earliest_readable_pre_boundary_layer is not None
            and max_pre_boundary_flip <= 0.10
        )

        per_seed[str(seed)] = {
            "split_meta": split_meta,
            "baseline": {
                "base_exact_match": float(base_eval["exact_match"]),
                "cf_exact_match": float(cf_eval["exact_match"]),
            },
            "boundary_layer": int(boundary_layer),
            "best_layer": int(best_layer),
            "whole_residual_at_boundary": seed_phase_a[boundary_layer],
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
        }
        _save_json(seed_dir / "summary.json", per_seed[str(seed)])

    phase_a_df = pd.DataFrame(phase_a_rows)
    phase_b_df = pd.DataFrame(phase_b_rows)
    phase_c_df = pd.DataFrame(phase_c_rows)
    phase_a_df.to_csv(output_dir / "phase_a_rows.csv", index=False)
    phase_b_df.to_csv(output_dir / "phase_b_rows.csv", index=False)
    phase_c_df.to_csv(output_dir / "phase_c_rows.csv", index=False)

    boundary_values = [int(per_seed[str(seed)]["boundary_layer"]) for seed in seeds]
    whole_rates = [float(per_seed[str(seed)]["whole_residual_at_boundary"]["flip_to_cf_rate"]) for seed in seeds]
    rank2_rates = [float(per_seed[str(seed)]["rank_results"]["rank_2"]["flip_to_cf_rate"]) for seed in seeds if "rank_2" in per_seed[str(seed)]["rank_results"]]
    mean_vector_rates = [float(per_seed[str(seed)]["mean_vector"]["flip_to_cf_rate"]) for seed in seeds]

    probe_at_b_minus_2 = []
    dissociation_flags = []
    family_types = []
    for seed in seeds:
        seed_payload = per_seed[str(seed)]
        probe_at_b_minus_2.append(float(seed_payload["probe_at_boundary_minus_2"]))
        dissociation_flags.append(bool(seed_payload["dissociation_confirmed"]))
        family_types.append(seed_payload["family_type"])

    family_type = max(set(family_types), key=family_types.count)
    summary = {
        "task": task_name,
        "task_type": spec["task_type"],
        "provenance": "fresh_suite_run",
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
            "whole_residual_flip_mean": float(np.mean(whole_rates)),
            "whole_residual_flip_bootstrap95": bootstrap_confidence_interval(np.asarray(whole_rates), n_boot=args.bootstrap_samples, seed=17),
            "rank2_flip_mean": float(np.mean(rank2_rates)) if rank2_rates else 0.0,
            "mean_vector_flip_mean": float(np.mean(mean_vector_rates)),
            "probe_at_boundary_minus_2_mean": float(np.mean(probe_at_b_minus_2)),
            "dissociation_rate": float(np.mean(dissociation_flags)),
            "late_family_type": family_type,
        },
        "per_seed": per_seed,
    }
    _save_json(output_dir / "summary.json", summary)
    return summary


def _extract_v23_reference() -> dict[str, Any]:
    paths = REFERENCE_BUNDLES["v2.3"]
    summary = _load_json(paths["summary"])
    phase_b = _load_json(paths["phase_b"])
    phase_c = _load_json(paths["phase_c"])

    whole_rate = float(summary["best_whole_residual_flip"])
    rank2_rate = float(summary["best_pca_rank2_flip"])
    family_type = _infer_family_type(
        whole_rate=whole_rate,
        mean_vector_rate=0.0,
        rank_rates={1: float(phase_c["rank_results"]["rank_1"]["flip_to_cf_rate"]),
                    2: rank2_rate,
                    4: float(phase_c["rank_results"]["rank_4"]["flip_to_cf_rate"]),
                    8: float(phase_c["rank_results"]["rank_8"]["flip_to_cf_rate"])},
    )

    boundary_layer = int(summary["earliest_causal_layer"])
    pre_probe_layer = boundary_layer - 2
    probe_entries = phase_b["probe_results"].values() if isinstance(phase_b["probe_results"], dict) else phase_b["probe_results"]
    probe_lookup = {
        int(entry["layer"]): float(entry["test_acc"])
        for entry in probe_entries
        if entry.get("position") == "answer_onset"
    }
    probe_at_b_minus_2 = probe_lookup.get(pre_probe_layer, 0.0)

    return {
        "task": "v2.3",
        "task_type": "semantic_category_switch",
        "provenance": "existing_formal_bundle",
        "aggregate": {
            "boundary_layer_mode": boundary_layer,
            "whole_residual_flip_mean": whole_rate,
            "rank2_flip_mean": rank2_rate,
            "mean_vector_flip_mean": 0.0,
            "probe_at_boundary_minus_2_mean": probe_at_b_minus_2,
            "dissociation_rate": 1.0 if int(summary["earliest_readable_layer"]) < boundary_layer else 0.0,
            "late_family_type": family_type,
        },
    }


def _extract_ioi_reference() -> dict[str, Any]:
    summary = _load_json(REFERENCE_BUNDLES["ioi"]["summary"])
    return {
        "task": "ioi",
        "task_type": "indirect_object_identification",
        "provenance": "existing_formal_bundle",
        "aggregate": {
            "boundary_layer_mode": int(round(np.mean([int(payload["boundary_layer"]) for payload in summary["per_seed"].values()]))),
            "whole_residual_flip_mean": float(summary["whole_residual"]["pooled_flip_rate"]),
            "rank2_flip_mean": float(summary["rank2"]["pooled_flip_rate"]),
            "mean_vector_flip_mean": 0.0,
            "probe_at_boundary_minus_2_mean": None,
            "dissociation_rate": None,
            "late_family_type": "unresolved",
        },
    }


def _extract_agree_reference() -> dict[str, Any]:
    step1 = _load_json(REFERENCE_BUNDLES["agree_disagree"]["step1"])
    step3 = _load_json(REFERENCE_BUNDLES["agree_disagree"]["step3"])
    step4 = _load_json(REFERENCE_BUNDLES["agree_disagree"]["step4"])
    boundary_rows = step1["layer_rows"]
    max_whole = max(float(row["whole_residual_flip_to_cf_rate"]) for row in boundary_rows)
    boundary_layer = next(
        int(row["layer"])
        for row in boundary_rows
        if float(row["whole_residual_flip_to_cf_rate"]) >= 0.75 * max_whole
    )
    return {
        "task": "agree_disagree",
        "task_type": "instruction_steering",
        "provenance": "existing_formal_bundle",
        "aggregate": {
            "boundary_layer_mode": boundary_layer,
            "whole_residual_flip_mean": float(max_whole),
            "rank2_flip_mean": float(step3["pca_rank2"]["flip_to_cf_rate"]),
            "mean_vector_flip_mean": float(step1["best_steering_flip_to_cf_rate"]),
            "probe_at_boundary_minus_2_mean": float(step4["candidate_probe_test_acc"]),
            "dissociation_rate": 1.0 if float(step4["candidate_probe_test_acc"]) >= 0.75 else 0.0,
            "late_family_type": "mean-vector",
        },
    }


def _extract_structswitch_reference() -> dict[str, Any]:
    phase_a = _load_json(REFERENCE_BUNDLES["structswitch"]["phase_a"])
    boundary_layer = int(phase_a["boundary_layer"])
    boundary_row = phase_a["per_layer"][f"layer_{boundary_layer}"]
    return {
        "task": "structswitch",
        "task_type": "structured_format_switch",
        "provenance": "existing_formal_bundle",
        "aggregate": {
            "boundary_layer_mode": boundary_layer,
            "whole_residual_flip_mean": float(boundary_row["flip_to_cf_rate"]),
            "rank2_flip_mean": None,
            "mean_vector_flip_mean": None,
            "probe_at_boundary_minus_2_mean": None,
            "dissociation_rate": None,
            "late_family_type": "unresolved",
        },
    }


def _extract_reference_task(task_name: str) -> dict[str, Any]:
    if task_name == "v2.3":
        return _extract_v23_reference()
    if task_name == "ioi":
        return _extract_ioi_reference()
    if task_name == "agree_disagree":
        return _extract_agree_reference()
    if task_name == "structswitch":
        return _extract_structswitch_reference()
    raise ValueError(f"No reference extractor for task {task_name}")


def _build_table_rows(task_payloads: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    compact_rows = []
    detailed_rows = []
    for payload in task_payloads:
        aggregate = payload["aggregate"]
        compact_rows.append(
            {
                "task": payload["task"],
                "type": payload["task_type"],
                "boundary": aggregate["boundary_layer_mode"],
                "wr_flip": aggregate["whole_residual_flip_mean"],
                "probe_at_b_minus_2": aggregate["probe_at_boundary_minus_2_mean"],
                "dissociation": aggregate["dissociation_rate"],
                "provenance": payload["provenance"],
            }
        )
        detailed_rows.append(
            {
                "task": payload["task"],
                "type": payload["task_type"],
                "late_boundary": aggregate["boundary_layer_mode"],
                "wr_flip": aggregate["whole_residual_flip_mean"],
                "pre_boundary_readable": aggregate["probe_at_boundary_minus_2_mean"],
                "late_family_type": aggregate["late_family_type"],
                "rank2_effect": aggregate["rank2_flip_mean"],
                "mean_vector_effect": aggregate["mean_vector_flip_mean"],
                "dissociation": aggregate["dissociation_rate"],
                "provenance": payload["provenance"],
            }
        )
    return pd.DataFrame(compact_rows), pd.DataFrame(detailed_rows)


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    boundary_layers = _parse_int_list(args.boundary_layers)
    probe_layers = _parse_int_list(args.probe_layers)
    rank_grid = _parse_int_list(args.rank_grid)
    requested_tasks = _parse_str_list(args.tasks)

    model = None
    tokenizer = None
    task_payloads = []
    try:
        fresh_tasks = [task for task in requested_tasks if task in GENERIC_TASK_SPECS]
        if fresh_tasks:
            model, tokenizer, _config = load_model_from_config(args.model_config)

        for task_name in requested_tasks:
            task_dir = output_dir / task_name
            task_dir.mkdir(parents=True, exist_ok=True)
            summary_path = task_dir / "summary.json"

            if summary_path.exists() and not args.rerun_existing:
                payload = _load_json(summary_path)
                task_payloads.append(payload)
                continue

            if task_name in GENERIC_TASK_SPECS:
                payload = _run_generic_task(
                    task_name=task_name,
                    model=model,
                    tokenizer=tokenizer,
                    args=args,
                    boundary_layers=boundary_layers,
                    probe_layers=probe_layers,
                    rank_grid=rank_grid,
                    output_dir=task_dir,
                )
            else:
                payload = _extract_reference_task(task_name)
                _save_json(summary_path, payload)

            task_payloads.append(payload)

        compact_df, detailed_df = _build_table_rows(task_payloads)
        compact_df.to_csv(output_dir / "task_generality_compact.csv", index=False)
        detailed_df.to_csv(output_dir / "task_generality_detailed.csv", index=False)

        final_summary = {
            "config": {
                "model_config": args.model_config,
                "tasks": requested_tasks,
                "seed_list": _parse_int_list(args.seed_list),
                "boundary_layers": boundary_layers,
                "probe_layers": probe_layers,
                "rank_grid": rank_grid,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "tasks": task_payloads,
            "artifacts": {
                "compact_table": str(output_dir / "task_generality_compact.csv"),
                "detailed_table": str(output_dir / "task_generality_detailed.csv"),
            },
        }
        _save_json(output_dir / "summary.json", final_summary)
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        try:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
