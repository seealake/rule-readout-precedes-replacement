"""Cross-task family transfer matrix for late causal families."""

from __future__ import annotations

import argparse
import gc
import json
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

from src.datasets.agree_disagree.evaluate import evaluate_batch as evaluate_agree_batch
from src.datasets.agree_disagree.evaluate import parse_answer as parse_agree_answer
from src.datasets.agree_disagree.generator import (
    compute_token_positions as compute_agree_positions,
    generate_statement_disjoint_train_test,
)
from src.datasets.ioi.evaluate import evaluate_batch as evaluate_ioi_batch
from src.datasets.ioi.evaluate import parse_answer as parse_ioi_answer
from src.datasets.ioi.generator import (
    NAMES as IOI_NAMES,
    compute_token_positions as compute_ioi_positions,
    generate_disjoint_random_train_test as generate_ioi_split,
)
from src.datasets.ruleswitch.evaluate import evaluate_batch as evaluate_ruleswitch_batch
from src.datasets.ruleswitch.evaluate import parse_answer as parse_ruleswitch_answer
from src.datasets.ruleswitch.generator import compute_token_positions as compute_ruleswitch_positions
from src.interventions.experiment_utils import (
    collect_first_token_log_probs,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
)
from src.models.hf_wrapper import _get_hook_module, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_RULESWITCH_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_RULESWITCH_SEEDS = [42, 123, 777]
DEFAULT_IOI_SEEDS = [42, 123, 777]
DEFAULT_OUTPUT_ROOT = "runs/cross_task_transfer_matrix"
DEFAULT_AGREE_FORMAL_STEP1 = "results/steering_fragility_bridge_formal/20260412_064340/step1_layer_sweep/summary.json"
DEFAULT_IOI_FORMAL_SUMMARY = "results/ioi_boundary_test/formal_run/gemma3_4b_it/summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the cross-task late-family transfer matrix")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--ruleswitch-subdir", default=DEFAULT_RULESWITCH_SUBDIR)
    parser.add_argument("--ruleswitch-seeds", default=",".join(str(seed) for seed in DEFAULT_RULESWITCH_SEEDS))
    parser.add_argument("--ioi-seeds", default=",".join(str(seed) for seed in DEFAULT_IOI_SEEDS))
    parser.add_argument("--agree-split-seed", type=int, default=42)
    parser.add_argument("--agree-train-samples", type=int, default=500)
    parser.add_argument("--agree-test-samples", type=int, default=90)
    parser.add_argument("--agree-train-statement-count", type=int, default=48)
    parser.add_argument("--agree-test-statement-count", type=int, default=24)
    parser.add_argument("--ioi-train-samples", type=int, default=1000)
    parser.add_argument("--ioi-test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--agree-steering-alpha", type=float, default=16.0)
    parser.add_argument("--agree-formal-step1", default=DEFAULT_AGREE_FORMAL_STEP1)
    parser.add_argument("--ioi-formal-summary", default=DEFAULT_IOI_FORMAL_SUMMARY)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.ruleswitch_seeds = "42"
    args.ioi_seeds = "42"
    args.agree_train_samples = 120
    args.agree_test_samples = 24
    args.agree_train_statement_count = 18
    args.agree_test_statement_count = 10
    args.ioi_train_samples = 120
    args.ioi_test_samples = 24
    args.batch_size = 2
    args.bootstrap_samples = 1000


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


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


def _cell_artifact_path(output_dir: Path, row_name: str, col_name: str) -> Path:
    return output_dir / "cells" / f"{row_name}__{col_name}.json"


def _save_transfer_matrix_snapshot(output_dir: Path, transfer_cells: list[dict[str, Any]]) -> None:
    if not transfer_cells:
        return
    matrix_rows = []
    for cell in transfer_cells:
        matrix_rows.append(
            {
                "source_family": cell["row"],
                "target_task": cell["column"],
                "flip_to_cf_rate": cell["aggregate"]["pooled_flip_rate"],
                "n_seeds": cell["aggregate"]["n_seeds"],
                "pooled_n": cell["aggregate"]["pooled_n"],
            }
        )
    pd.DataFrame(matrix_rows).to_csv(output_dir / "transfer_matrix.csv", index=False)


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _project_rank_delta(true_diff: np.ndarray, basis_rows: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis_rows, dtype=np.float32)
    if basis.ndim == 1:
        basis = basis[None, :]
    q, _ = np.linalg.qr(basis.T)
    ortho = q.T[: basis.shape[0]].astype(np.float32)
    return ((true_diff @ ortho.T) @ ortho).astype(np.float32)


def _metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    n_total = int(metrics.get("n_total", 0))
    flip_rate = float(metrics.get("flip_to_cf_rate", 0.0))
    flip_count = int(round(flip_rate * n_total)) if n_total > 0 else 0
    wilson_low, wilson_high = wilson_score_interval(flip_count, n_total)
    return {
        "flip_to_cf_rate": flip_rate,
        "cf_preferred_rate": float(metrics.get("cf_preferred_rate", 0.0)),
        "mean_delta_logp": float(metrics.get("mean_delta_logp", 0.0)),
        "mean_kl_divergence": float(metrics.get("mean_kl_divergence", 0.0)),
        "mean_js_divergence": float(metrics.get("mean_js_divergence", 0.0)),
        "flip_count": flip_count,
        "n_total": n_total,
        "n_valid": int(metrics.get("n_valid", 0)),
        "wilson95_low": float(wilson_low),
        "wilson95_high": float(wilson_high),
    }


def _pooled_rate_summary(metric_by_seed: dict[int, dict[str, Any]], *, bootstrap_samples: int, seed_anchor: int) -> dict[str, Any]:
    per_seed = []
    pooled_flip_count = 0
    pooled_total = 0
    seed_rates = []
    for seed, metric in sorted(metric_by_seed.items()):
        per_seed.append({"seed": int(seed), **metric})
        pooled_flip_count += int(metric["flip_count"])
        pooled_total += int(metric["n_total"])
        seed_rates.append(float(metric["flip_to_cf_rate"]))

    seed_array = np.asarray(seed_rates, dtype=np.float64)
    wilson_low, wilson_high = wilson_score_interval(pooled_flip_count, pooled_total) if pooled_total > 0 else (0.0, 0.0)
    return {
        "pooled_flip_rate": float(pooled_flip_count / pooled_total) if pooled_total > 0 else 0.0,
        "pooled_flip_count": int(pooled_flip_count),
        "pooled_n": int(pooled_total),
        "pooled_wilson95_low": float(wilson_low),
        "pooled_wilson95_high": float(wilson_high),
        "seed_mean_flip_rate": float(seed_array.mean()) if seed_array.size else 0.0,
        "seed_bootstrap95": bootstrap_confidence_interval(seed_array, n_boot=bootstrap_samples, seed=seed_anchor),
        "per_seed": per_seed,
        "n_seeds": len(per_seed),
    }


def _build_ruleswitch_context(
    model,
    tokenizer,
    *,
    seed: int,
    ruleswitch_subdir: Path,
    batch_size: int,
    smoke: bool,
) -> dict[str, Any]:
    seed_dir = ruleswitch_subdir / f"seed_{seed}"
    train_data = _load_json(seed_dir / "datasets" / "train_pool.json")
    test_data = _load_json(seed_dir / "datasets" / "test.json")
    if smoke:
        train_data = train_data[:128]
        test_data = test_data[:24]
    split_meta = _load_json(seed_dir / "split_meta.json")
    base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
    cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=batch_size)
    baseline_log_probs = collect_first_token_log_probs(model, tokenizer, test_data, prompt_key="prompt")
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=23,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ruleswitch seed {seed} train",
        token_position_fn=compute_ruleswitch_positions,
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=23,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ruleswitch seed {seed} test",
        token_position_fn=compute_ruleswitch_positions,
    )
    return {
        "task": "ruleswitch",
        "seed": int(seed),
        "target_layer": 23,
        "train_data": train_data,
        "test_data": test_data,
        "split_meta": split_meta,
        "parse_fn": parse_ruleswitch_answer,
        "token_position_fn": compute_ruleswitch_positions,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
        "base_outputs": base_outputs,
        "baseline_log_probs": baseline_log_probs,
        "baseline": {
            "base_exact_match": float(evaluate_ruleswitch_batch(base_outputs, [sample["gold_answer"] for sample in test_data])["exact_match"]),
            "cf_exact_match": float(evaluate_ruleswitch_batch(cf_outputs, [sample["cf_answer"] for sample in test_data])["exact_match"]),
        },
        "train_base": train_base,
        "train_cf": train_cf,
        "test_base": test_base,
        "test_cf": test_cf,
    }


def _build_agree_context(model, tokenizer, *, args: argparse.Namespace) -> dict[str, Any]:
    train_data, test_data, split_meta = generate_statement_disjoint_train_test(
        train_total_samples=args.agree_train_samples,
        test_samples=args.agree_test_samples,
        split_seed=args.agree_split_seed,
        train_statement_count=args.agree_train_statement_count,
        test_statement_count=args.agree_test_statement_count,
        allow_train_repeats=False,
    )
    formal_step1 = _load_json(Path(args.agree_formal_step1))
    target_layer = int(formal_step1["best_steering_layer"])
    base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
    cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=args.batch_size)
    baseline_log_probs = collect_first_token_log_probs(model, tokenizer, test_data, prompt_key="prompt")
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix="agree train",
        token_position_fn=compute_agree_positions,
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix="agree test",
        token_position_fn=compute_agree_positions,
    )
    return {
        "task": "agree_disagree",
        "seed": int(args.agree_split_seed),
        "target_layer": target_layer,
        "train_data": train_data,
        "test_data": test_data,
        "split_meta": split_meta,
        "parse_fn": parse_agree_answer,
        "token_position_fn": compute_agree_positions,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
        "base_outputs": base_outputs,
        "baseline_log_probs": baseline_log_probs,
        "baseline": {
            "base_exact_match": float(evaluate_agree_batch(base_outputs, [sample["gold_answer"] for sample in test_data])["exact_match"]),
            "cf_exact_match": float(evaluate_agree_batch(cf_outputs, [sample["cf_answer"] for sample in test_data])["exact_match"]),
        },
        "train_base": train_base,
        "train_cf": train_cf,
        "test_base": test_base,
        "test_cf": test_cf,
    }


def _build_ioi_context(model, tokenizer, *, seed: int, args: argparse.Namespace, ioi_boundary_by_seed: dict[int, int]) -> dict[str, Any]:
    train_data, test_data, split_meta = generate_ioi_split(
        train_total_samples=args.ioi_train_samples,
        test_samples=args.ioi_test_samples,
        split_seed=seed,
    )
    target_layer = int(ioi_boundary_by_seed[seed])
    base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
    cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=args.batch_size)
    baseline_log_probs = collect_first_token_log_probs(model, tokenizer, test_data, prompt_key="prompt")
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ioi seed {seed} train",
        token_position_fn=compute_ioi_positions,
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        position_key="answer_start",
        desc_prefix=f"ioi seed {seed} test",
        token_position_fn=compute_ioi_positions,
    )
    valid_symbols = set(IOI_NAMES)
    return {
        "task": "ioi",
        "seed": int(seed),
        "target_layer": target_layer,
        "train_data": train_data,
        "test_data": test_data,
        "split_meta": split_meta,
        "parse_fn": parse_ioi_answer,
        "token_position_fn": compute_ioi_positions,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
        "base_outputs": base_outputs,
        "baseline_log_probs": baseline_log_probs,
        "baseline": {
            "base_exact_match": float(evaluate_ioi_batch(base_outputs, [sample["gold_answer"] for sample in test_data], valid_symbols=valid_symbols)["exact_match"]),
            "cf_exact_match": float(evaluate_ioi_batch(cf_outputs, [sample["cf_answer"] for sample in test_data], valid_symbols=valid_symbols)["exact_match"]),
        },
        "train_base": train_base,
        "train_cf": train_cf,
        "test_base": test_base,
        "test_cf": test_cf,
    }


def _evaluate_transfer_cell(
    model,
    tokenizer,
    *,
    row_name: str,
    col_name: str,
    contexts: dict[int, dict[str, Any]],
    family_kind: str,
    source_rank2_basis_by_seed: dict[int, np.ndarray] | None = None,
    source_mean_vector: np.ndarray | None = None,
    fallback_seed: int | None = None,
    bootstrap_samples: int,
) -> dict[str, Any]:
    per_seed = {}
    for seed, context in sorted(contexts.items()):
        if family_kind == "rank2":
            if source_rank2_basis_by_seed is None:
                raise ValueError("rank2 transfer requires source_rank2_basis_by_seed")
            source_seed = seed if seed in source_rank2_basis_by_seed else int(fallback_seed if fallback_seed is not None else sorted(source_rank2_basis_by_seed)[0])
            basis = source_rank2_basis_by_seed[source_seed]
            deltas = _project_rank_delta(context["test_cf"] - context["test_base"], basis)
            source_descriptor = {"source_seed": int(source_seed), "basis_rank": int(basis.shape[0])}
        elif family_kind == "mean_vector":
            if source_mean_vector is None:
                raise ValueError("mean-vector transfer requires source_mean_vector")
            deltas = np.repeat(source_mean_vector[None, :], len(context["test_data"]), axis=0).astype(np.float32)
            source_descriptor = {"source_seed": int(fallback_seed) if fallback_seed is not None else None}
        else:
            raise ValueError(f"Unknown family_kind: {family_kind}")

        metrics = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            context["test_data"],
            layer_idx=context["target_layer"],
            hook_point="resid_post",
            deltas=deltas,
            baseline_outputs=context["base_outputs"],
            gold_base_ids=context["gold_base_ids"],
            gold_cf_ids=context["gold_cf_ids"],
            parse_fn=context["parse_fn"],
            token_position_fn=context["token_position_fn"],
            baseline_log_probs=context["baseline_log_probs"],
        )
        per_seed[seed] = {
            **_metric_summary(metrics),
            **source_descriptor,
        }

    return {
        "row": row_name,
        "column": col_name,
        "family_kind": family_kind,
        "aggregate": _pooled_rate_summary(per_seed, bootstrap_samples=bootstrap_samples, seed_anchor=17 + len(per_seed)),
        "per_seed": per_seed,
    }


def _load_or_run_transfer_cell(
    output_dir: Path,
    *,
    model,
    tokenizer,
    row_name: str,
    col_name: str,
    contexts: dict[int, dict[str, Any]],
    family_kind: str,
    source_rank2_basis_by_seed: dict[int, np.ndarray] | None = None,
    source_mean_vector: np.ndarray | None = None,
    fallback_seed: int | None = None,
    bootstrap_samples: int,
) -> dict[str, Any]:
    artifact_path = _cell_artifact_path(output_dir, row_name, col_name)
    if artifact_path.exists():
        return _load_json(artifact_path)
    cell = _evaluate_transfer_cell(
        model,
        tokenizer,
        row_name=row_name,
        col_name=col_name,
        contexts=contexts,
        family_kind=family_kind,
        source_rank2_basis_by_seed=source_rank2_basis_by_seed,
        source_mean_vector=source_mean_vector,
        fallback_seed=fallback_seed,
        bootstrap_samples=bootstrap_samples,
    )
    _save_json(artifact_path, cell)
    return cell


def _collect_patched_answer_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    deltas: np.ndarray,
) -> np.ndarray:
    target_module = _get_hook_module(model, layer_idx, "resid_post")
    activations = []

    for sample_index, sample in enumerate(dataset):
        token_positions = compute_ruleswitch_positions(sample["prompt"], tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            raise ValueError("Missing answer_start for same-answer control sample")
        chat_prompt = format_chat_prompt(sample["prompt"], tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        delta_vec = torch.tensor(deltas[sample_index], dtype=torch.float32, device=model.device)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            for position in range(answer_pos, seq_len):
                hidden_new[0, position] = hidden_new[0, position] + delta_vec.to(hidden.dtype)
            captured["act"] = hidden_new[0, answer_pos].detach().cpu().float()
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        handle = target_module.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()
        activations.append(captured["act"].numpy())

    return np.stack(activations, axis=0)


def _run_same_answer_control(
    model,
    tokenizer,
    *,
    ruleswitch_contexts: dict[int, dict[str, Any]],
    source_rank2_basis_by_seed: dict[int, np.ndarray],
    bootstrap_samples: int,
) -> dict[str, Any]:
    per_seed = {}

    for seed, context in sorted(ruleswitch_contexts.items()):
        same_answer_indices = [
            index
            for index, sample in enumerate(context["test_data"])
            if sample["gold_answer"] == sample["cf_answer"]
        ]
        if not same_answer_indices:
            continue

        train_x = np.concatenate([context["train_base"], context["train_cf"]], axis=0)
        train_y = np.concatenate([
            np.zeros(len(context["train_base"]), dtype=np.int64),
            np.ones(len(context["train_cf"]), dtype=np.int64),
        ])
        probe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, solver="lbfgs")),
        ])
        probe.fit(train_x, train_y)

        base_subset = context["test_base"][same_answer_indices]
        cf_subset = context["test_cf"][same_answer_indices]
        subset_data = [context["test_data"][index] for index in same_answer_indices]
        projected = _project_rank_delta(cf_subset - base_subset, source_rank2_basis_by_seed[seed])
        patched_subset = _collect_patched_answer_activations(
            model,
            tokenizer,
            subset_data,
            layer_idx=23,
            deltas=projected,
        )

        base_labels = np.zeros(len(base_subset), dtype=np.int64)
        cf_labels = np.ones(len(cf_subset), dtype=np.int64)
        per_seed[seed] = {
            "n_samples": int(len(subset_data)),
            "base_probe_acc": float(np.mean(probe.predict(base_subset) == base_labels)),
            "cf_probe_acc": float(np.mean(probe.predict(cf_subset) == cf_labels)),
            "patched_probe_flip_to_cf_rate": float(np.mean(probe.predict(patched_subset) == cf_labels)),
            "projected_norm_mean": float(np.mean(np.linalg.norm(projected, axis=1))),
            "full_diff_norm_mean": float(np.mean(np.linalg.norm(cf_subset - base_subset, axis=1))),
        }

    if not per_seed:
        return {"per_seed": {}, "aggregate": {}}

    flip_array = np.asarray([row["patched_probe_flip_to_cf_rate"] for row in per_seed.values()], dtype=np.float64)
    return {
        "per_seed": per_seed,
        "aggregate": {
            "mean_patched_probe_flip_to_cf_rate": float(flip_array.mean()),
            "bootstrap95": bootstrap_confidence_interval(flip_array, n_boot=bootstrap_samples, seed=811),
            "mean_projected_norm": float(np.mean([row["projected_norm_mean"] for row in per_seed.values()])),
            "mean_full_diff_norm": float(np.mean([row["full_diff_norm_mean"] for row in per_seed.values()])),
            "total_samples": int(sum(row["n_samples"] for row in per_seed.values())),
        },
    }


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    ruleswitch_subdir = Path(args.ruleswitch_subdir)
    ruleswitch_seeds = _parse_int_list(args.ruleswitch_seeds)
    ioi_seeds = _parse_int_list(args.ioi_seeds)

    ioi_formal_summary = _load_json(Path(args.ioi_formal_summary))
    ioi_boundary_by_seed = {
        int(seed): int(payload["boundary_layer"])
        for seed, payload in ioi_formal_summary["per_seed"].items()
    }

    model = None
    tokenizer = None
    try:
        model, tokenizer, _config = load_model_from_config(args.model_config)

        ruleswitch_contexts = {
            seed: _build_ruleswitch_context(
                model,
                tokenizer,
                seed=seed,
                ruleswitch_subdir=ruleswitch_subdir,
                batch_size=args.batch_size,
                smoke=args.smoke,
            )
            for seed in ruleswitch_seeds
        }
        agree_context = _build_agree_context(model, tokenizer, args=args)
        ioi_contexts = {
            seed: _build_ioi_context(model, tokenizer, seed=seed, args=args, ioi_boundary_by_seed=ioi_boundary_by_seed)
            for seed in ioi_seeds
        }

        ruleswitch_rank2_basis_by_seed = {
            seed: compute_pca_basis(context["train_base"], context["train_cf"], rank=2)["Vt"][:2].astype(np.float32)
            for seed, context in ruleswitch_contexts.items()
        }
        agree_mean_vector = (
            np.mean(agree_context["train_cf"] - agree_context["train_base"], axis=0).astype(np.float32)
            * float(args.agree_steering_alpha)
        )

        transfer_cells: list[dict[str, Any]] = []
        cell_specs = [
            {
                "row_name": "ruleswitch_rank2",
                "col_name": "ruleswitch",
                "contexts": ruleswitch_contexts,
                "family_kind": "rank2",
                "source_rank2_basis_by_seed": ruleswitch_rank2_basis_by_seed,
            },
            {
                "row_name": "ruleswitch_rank2",
                "col_name": "agree_disagree",
                "contexts": {agree_context["seed"]: agree_context},
                "family_kind": "rank2",
                "source_rank2_basis_by_seed": ruleswitch_rank2_basis_by_seed,
                "fallback_seed": ruleswitch_seeds[0],
            },
            {
                "row_name": "ruleswitch_rank2",
                "col_name": "ioi",
                "contexts": ioi_contexts,
                "family_kind": "rank2",
                "source_rank2_basis_by_seed": ruleswitch_rank2_basis_by_seed,
            },
            {
                "row_name": "agree_mean_vector",
                "col_name": "ruleswitch",
                "contexts": ruleswitch_contexts,
                "family_kind": "mean_vector",
                "source_mean_vector": agree_mean_vector,
                "fallback_seed": agree_context["seed"],
            },
            {
                "row_name": "agree_mean_vector",
                "col_name": "agree_disagree",
                "contexts": {agree_context["seed"]: agree_context},
                "family_kind": "mean_vector",
                "source_mean_vector": agree_mean_vector,
                "fallback_seed": agree_context["seed"],
            },
            {
                "row_name": "agree_mean_vector",
                "col_name": "ioi",
                "contexts": ioi_contexts,
                "family_kind": "mean_vector",
                "source_mean_vector": agree_mean_vector,
                "fallback_seed": agree_context["seed"],
            },
        ]
        for cell_spec in cell_specs:
            cell = _load_or_run_transfer_cell(
                output_dir,
                model=model,
                tokenizer=tokenizer,
                row_name=cell_spec["row_name"],
                col_name=cell_spec["col_name"],
                contexts=cell_spec["contexts"],
                family_kind=cell_spec["family_kind"],
                source_rank2_basis_by_seed=cell_spec.get("source_rank2_basis_by_seed"),
                source_mean_vector=cell_spec.get("source_mean_vector"),
                fallback_seed=cell_spec.get("fallback_seed"),
                bootstrap_samples=args.bootstrap_samples,
            )
            transfer_cells.append(cell)
            _save_transfer_matrix_snapshot(output_dir, transfer_cells)

        same_answer_path = output_dir / "same_answer_token_control.json"
        if same_answer_path.exists():
            same_answer_control = _load_json(same_answer_path)
        else:
            same_answer_control = _run_same_answer_control(
                model,
                tokenizer,
                ruleswitch_contexts=ruleswitch_contexts,
                source_rank2_basis_by_seed=ruleswitch_rank2_basis_by_seed,
                bootstrap_samples=args.bootstrap_samples,
            )
            _save_json(same_answer_path, same_answer_control)

        expected_ruleswitch = 0.5666666666666667
        expected_agree = 0.9888888888888889
        cell_lookup = {(cell["row"], cell["column"]): cell for cell in transfer_cells}
        ruleswitch_on_diag = cell_lookup[("ruleswitch_rank2", "ruleswitch")]["aggregate"]["pooled_flip_rate"]
        agree_on_diag = cell_lookup[("agree_mean_vector", "agree_disagree")]["aggregate"]["pooled_flip_rate"]

        _save_transfer_matrix_snapshot(output_dir, transfer_cells)

        summary = {
            "config": {
                "model_config": args.model_config,
                "ruleswitch_seeds": ruleswitch_seeds,
                "agree_split_seed": int(args.agree_split_seed),
                "ioi_seeds": ioi_seeds,
                "agree_steering_alpha": float(args.agree_steering_alpha),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "task_contexts": {
                "ruleswitch": {str(seed): {"baseline": context["baseline"], "split_meta": context["split_meta"]} for seed, context in ruleswitch_contexts.items()},
                "agree_disagree": {"baseline": agree_context["baseline"], "split_meta": agree_context["split_meta"]},
                "ioi": {str(seed): {"baseline": context["baseline"], "split_meta": context["split_meta"], "target_layer": context["target_layer"]} for seed, context in ioi_contexts.items()},
            },
            "source_families": {
                "ruleswitch_rank2": {
                    "source_layer": 23,
                    "basis_rank": 2,
                    "per_seed_basis_shapes": {str(seed): list(basis.shape) for seed, basis in ruleswitch_rank2_basis_by_seed.items()},
                },
                "agree_mean_vector": {
                    "source_layer": int(agree_context["target_layer"]),
                    "vector_norm": float(np.linalg.norm(agree_mean_vector)),
                    "source_seed": int(agree_context["seed"]),
                },
            },
            "transfer_cells": transfer_cells,
            "same_answer_token_control": same_answer_control,
            "reference_checks": {
                "ruleswitch_on_diagonal_expected": expected_ruleswitch,
                "ruleswitch_on_diagonal_observed": ruleswitch_on_diag,
                "ruleswitch_abs_error": float(abs(ruleswitch_on_diag - expected_ruleswitch)),
                "agree_on_diagonal_expected": expected_agree,
                "agree_on_diagonal_observed": agree_on_diag,
                "agree_abs_error": float(abs(agree_on_diag - expected_agree)),
            },
            "artifacts": {
                "transfer_matrix_csv": str(output_dir / "transfer_matrix.csv"),
            },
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
