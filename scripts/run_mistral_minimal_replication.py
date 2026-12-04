"""Minimal cross-architecture replication on Mistral-7B-Instruct."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.datasets.ruleswitch.evaluate import evaluate_batch
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.model_configs import load_model_config, load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_DIRECTION3_BUNDLE = "results/direction3_linear_ceiling/20260412_093331"
DEFAULT_OUTPUT_ROOT = "runs/mistral_minimal_replication"
DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_RANKS = [1, 2, 4, 8, 16, 32]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Mistral-7B minimal replication")
    parser.add_argument("--model-config", default="mistral_7b_instruct")
    parser.add_argument("--direction3-bundle", default=DEFAULT_DIRECTION3_BUNDLE)
    parser.add_argument("--direction3-subdir", default="c3_1_rank_sweep")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--rank-grid", default=",".join(str(rank) for rank in DEFAULT_RANKS))
    parser.add_argument("--readout-threshold", type=float, default=0.95)
    parser.add_argument("--behavior-threshold", type=float, default=0.75)
    parser.add_argument("--base-threshold", type=float, default=None)
    parser.add_argument("--cf-threshold", type=float, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.rank_grid = "1,2,4"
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


def _resolve_boundary_layers(model_config_name: str) -> tuple[list[int], list[int]]:
    config = load_model_config(model_config_name)
    core = config.get("core_replication", {})
    phase_a = core.get("phase_a_layers")
    probe_layers = core.get("probe_layers")
    if not phase_a or not probe_layers:
        raise ValueError(f"Model config {model_config_name} must define phase_a_layers and probe_layers")
    return [int(layer) for layer in phase_a], [int(layer) for layer in probe_layers]


def _metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    n_total = int(metrics.get("n_total", 0))
    flip_rate = float(metrics.get("flip_to_cf_rate", 0.0))
    flip_count = int(round(flip_rate * n_total)) if n_total > 0 else 0
    wilson_low, wilson_high = wilson_score_interval(flip_count, n_total)
    return {
        "flip_to_cf_rate": flip_rate,
        "cf_preferred_rate": float(metrics.get("cf_preferred_rate", 0.0)),
        "mean_delta_logp": float(metrics.get("mean_delta_logp", 0.0)),
        "std_delta_logp": float(metrics.get("std_delta_logp", 0.0)),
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
    wilson_low, wilson_high = wilson_score_interval(pooled_flip_count, pooled_total)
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


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    denom = float(np.linalg.norm(vector))
    if denom <= 0:
        return np.zeros_like(vector, dtype=np.float32)
    return (np.asarray(vector, dtype=np.float32) / denom).astype(np.float32)


def _project_rank_delta(true_diff: np.ndarray, basis_rows: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis_rows, dtype=np.float32)
    if basis.ndim == 1:
        basis = basis[None, :]
    q, _ = np.linalg.qr(basis.T)
    ortho = q.T[: basis.shape[0]].astype(np.float32)
    return ((true_diff @ ortho.T) @ ortho).astype(np.float32)


def _load_seed_split(bundle: Path, subdir: str, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    seed_dir = bundle / subdir / f"seed_{seed}"
    train_data = _load_json(seed_dir / "datasets" / "train_pool.json")
    test_data = _load_json(seed_dir / "datasets" / "test.json")
    split_meta = _load_json(seed_dir / "split_meta.json")
    return train_data, test_data, split_meta


def _fit_binary_probe(train_base: np.ndarray, train_cf: np.ndarray, test_base: np.ndarray, test_cf: np.ndarray) -> dict[str, Any]:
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

    scaler = pipeline.named_steps["scale"]
    clf = pipeline.named_steps["clf"]
    coef_scaled = clf.coef_[0].astype(np.float32)
    safe_scales = np.where(np.asarray(getattr(scaler, "scale_", np.ones_like(coef_scaled))) > 0, scaler.scale_, 1.0)
    direction = _normalize_vector(coef_scaled / safe_scales)
    if float(np.mean(train_cf @ direction) - np.mean(train_base @ direction)) < 0:
        direction = -direction

    return {
        "direction": direction,
        "train_acc": float(np.mean(train_pred == y_train)),
        "test_acc": float(np.mean(test_pred == y_test)),
    }


def _plot_boundary_curve(boundary_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for seed, seed_df in boundary_df.groupby("seed"):
        ax.plot(seed_df["layer"], seed_df["flip_to_cf_rate"], alpha=0.25, linewidth=1.2)
    mean_df = boundary_df.groupby("layer", as_index=False)["flip_to_cf_rate"].mean()
    ax.plot(mean_df["layer"], mean_df["flip_to_cf_rate"], color="#1B4965", linewidth=2.5, marker="o")
    ax.set_title("Mistral whole-residual boundary sweep")
    ax.set_xlabel("layer")
    ax.set_ylabel("flip_to_cf_rate")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_rank_curve(rank_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for seed, seed_df in rank_df.groupby("seed"):
        ax.plot(seed_df["rank"], seed_df["flip_to_cf_rate"], alpha=0.25, linewidth=1.2, marker="o")
    mean_df = rank_df.groupby("rank", as_index=False)["flip_to_cf_rate"].mean()
    ax.plot(mean_df["rank"], mean_df["flip_to_cf_rate"], color="#C44536", linewidth=2.5, marker="o")
    ax.set_title("Mistral late-family rank sweep")
    ax.set_xlabel("rank")
    ax.set_ylabel("flip_to_cf_rate")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_readout_curve(readout_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for seed, seed_df in readout_df.groupby("seed"):
        ax.plot(seed_df["layer"], seed_df["test_acc"], alpha=0.25, linewidth=1.2, marker="o")
    mean_df = readout_df.groupby("layer", as_index=False)["test_acc"].mean()
    ax.plot(mean_df["layer"], mean_df["test_acc"], color="#5B8E7D", linewidth=2.5, marker="o")
    ax.set_title("Mistral readout probe sweep")
    ax.set_xlabel("layer")
    ax.set_ylabel("probe test accuracy")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    if args.base_threshold is None:
        args.base_threshold = args.behavior_threshold
    if args.cf_threshold is None:
        args.cf_threshold = args.behavior_threshold
    seeds = _parse_int_list(args.seed_list)
    rank_grid = _parse_int_list(args.rank_grid)
    boundary_layers, probe_layers = _resolve_boundary_layers(args.model_config)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    try:
        model, tokenizer, _model_config = load_model_from_config(args.model_config)
    except Exception as exc:
        summary = {
            "config": {
                "model_config": args.model_config,
                "boundary_layers": boundary_layers,
                "probe_layers": probe_layers,
                "direction3_bundle": args.direction3_bundle,
                "direction3_subdir": args.direction3_subdir,
                "seeds": seeds,
                "rank_grid": rank_grid,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "status": "blocked_missing_local_weights",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        _save_json(output_dir / "summary.json", summary)
        return

    direction3_bundle = Path(args.direction3_bundle)

    try:
        baseline_by_seed = {}
        whole_by_seed = {}
        rank2_by_seed = {}
        boundary_rows = []
        rank_rows = []
        readout_rows = []
        per_seed = {}

        for seed in seeds:
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            train_data, test_data, split_meta = _load_seed_split(direction3_bundle, args.direction3_subdir, seed)

            base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            cf_outputs = generate_baseline_outputs(model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=args.batch_size)
            base_eval = evaluate_batch(base_outputs, [sample["gold_answer"] for sample in test_data])
            cf_eval = evaluate_batch(cf_outputs, [sample["cf_answer"] for sample in test_data])
            baseline_by_seed[seed] = {
                "base_exact_match": float(base_eval["exact_match"]),
                "cf_exact_match": float(cf_eval["exact_match"]),
            }

            eval_ctx = {
                "baseline_outputs": base_outputs,
                "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
                "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
            }

            seed_boundary_metrics = {}
            for layer_idx in boundary_layers:
                cf_sequences = cache_sequence_activations(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    prompt_key="cf_prompt",
                    desc=f"Mistral seed {seed} cache cf L{layer_idx}",
                )
                try:
                    metrics = run_answer_onset_window_patching(
                        model,
                        tokenizer,
                        test_data,
                        layer_idx=layer_idx,
                        hook_point="resid_post",
                        source_sequences=cf_sequences,
                        source_prompt_key="cf_prompt",
                        baseline_outputs=eval_ctx["baseline_outputs"],
                        gold_base_ids=eval_ctx["gold_base_ids"],
                        gold_cf_ids=eval_ctx["gold_cf_ids"],
                    )
                finally:
                    del cf_sequences
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                summary = _metric_summary(metrics)
                seed_boundary_metrics[layer_idx] = summary
                boundary_rows.append({"seed": int(seed), "layer": int(layer_idx), **summary})

            best_layer = max(seed_boundary_metrics, key=lambda layer_idx: seed_boundary_metrics[layer_idx]["flip_to_cf_rate"])
            best_whole_rate = seed_boundary_metrics[best_layer]["flip_to_cf_rate"]
            threshold = 0.5 * best_whole_rate
            boundary_layer = min(
                (layer_idx for layer_idx in boundary_layers if seed_boundary_metrics[layer_idx]["flip_to_cf_rate"] >= threshold),
                default=best_layer,
            )
            whole_by_seed[seed] = seed_boundary_metrics[best_layer]

            train_base, train_cf = collect_paired_token_activations(
                model,
                tokenizer,
                train_data,
                layer_idx=best_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"Mistral seed {seed} train",
            )
            test_base, test_cf = collect_paired_token_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=best_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"Mistral seed {seed} test",
            )
            train_diff = (train_cf - train_base).astype(np.float32)
            test_diff = (test_cf - test_base).astype(np.float32)
            pca_info = compute_pca_basis(train_base, train_cf, rank=max(rank_grid))
            for rank in rank_grid:
                rank_basis = np.asarray(pca_info["Vt"][:rank], dtype=np.float32)
                metrics = run_answer_onset_delta_intervention(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=best_layer,
                    hook_point="resid_post",
                    deltas=_project_rank_delta(test_diff, rank_basis),
                    baseline_outputs=eval_ctx["baseline_outputs"],
                    gold_base_ids=eval_ctx["gold_base_ids"],
                    gold_cf_ids=eval_ctx["gold_cf_ids"],
                )
                summary = _metric_summary(metrics)
                rank_rows.append({"seed": int(seed), "rank": int(rank), **summary})
                if rank == 2:
                    rank2_by_seed[seed] = summary

            best_probe_layer = None
            earliest_readable_layer = None
            best_probe_acc = -1.0
            for layer_idx in probe_layers:
                probe_train_base, probe_train_cf = collect_paired_token_activations(
                    model,
                    tokenizer,
                    train_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    position_key="answer_start",
                    desc_prefix=f"Mistral seed {seed} probe train L{layer_idx}",
                )
                probe_test_base, probe_test_cf = collect_paired_token_activations(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    position_key="answer_start",
                    desc_prefix=f"Mistral seed {seed} probe test L{layer_idx}",
                )
                probe = _fit_binary_probe(probe_train_base, probe_train_cf, probe_test_base, probe_test_cf)
                readout_rows.append(
                    {
                        "seed": int(seed),
                        "layer": int(layer_idx),
                        "train_acc": float(probe["train_acc"]),
                        "test_acc": float(probe["test_acc"]),
                    }
                )
                if probe["test_acc"] > best_probe_acc:
                    best_probe_acc = float(probe["test_acc"])
                    best_probe_layer = int(layer_idx)
                if earliest_readable_layer is None and probe["test_acc"] >= args.readout_threshold:
                    earliest_readable_layer = int(layer_idx)

            per_seed[seed] = {
                "split_meta": split_meta,
                "baseline": baseline_by_seed[seed],
                "best_layer": int(best_layer),
                "boundary_layer": int(boundary_layer),
                "whole_residual_at_best_layer": seed_boundary_metrics[best_layer],
                "best_probe_layer": best_probe_layer,
                "best_probe_acc": best_probe_acc,
                "earliest_readable_layer": earliest_readable_layer,
            }
            _save_json(seed_dir / "summary.json", per_seed[seed])

        boundary_df = pd.DataFrame(boundary_rows)
        rank_df = pd.DataFrame(rank_rows)
        readout_df = pd.DataFrame(readout_rows)
        boundary_df.to_csv(output_dir / "boundary_rows.csv", index=False)
        rank_df.to_csv(output_dir / "rank_rows.csv", index=False)
        readout_df.to_csv(output_dir / "readout_rows.csv", index=False)
        _plot_boundary_curve(boundary_df, output_dir / "boundary_curve.png")
        _plot_rank_curve(rank_df, output_dir / "rank_sweep.png")
        _plot_readout_curve(readout_df, output_dir / "readout_curve.png")

        mean_base_acc = float(np.mean([row["base_exact_match"] for row in baseline_by_seed.values()]))
        mean_cf_acc = float(np.mean([row["cf_exact_match"] for row in baseline_by_seed.values()]))
        summary = {
            "config": {
                "model_config": args.model_config,
                "boundary_layers": boundary_layers,
                "probe_layers": probe_layers,
                "direction3_bundle": str(direction3_bundle),
                "direction3_subdir": args.direction3_subdir,
                "seeds": seeds,
                "rank_grid": rank_grid,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "baseline": {
                "per_seed": {str(seed): metrics for seed, metrics in baseline_by_seed.items()},
                "mean_base_exact_match": mean_base_acc,
                "mean_cf_exact_match": mean_cf_acc,
                "base_threshold": float(args.base_threshold),
                "cf_threshold": float(args.cf_threshold),
                "gate_passed": bool(mean_base_acc >= args.base_threshold and mean_cf_acc >= args.cf_threshold),
            },
            "whole_residual": _pooled_rate_summary(whole_by_seed, bootstrap_samples=args.bootstrap_samples, seed_anchor=17),
            "rank2": _pooled_rate_summary(rank2_by_seed, bootstrap_samples=args.bootstrap_samples, seed_anchor=31),
            "readout": {
                "per_seed": {str(seed): {"best_probe_layer": per_seed[seed]["best_probe_layer"], "best_probe_acc": per_seed[seed]["best_probe_acc"], "earliest_readable_layer": per_seed[seed]["earliest_readable_layer"]} for seed in seeds},
                "mean_best_probe_acc": float(np.mean([per_seed[seed]["best_probe_acc"] for seed in seeds])),
            },
            "per_seed": per_seed,
        }
        _save_json(output_dir / "summary.json", summary)
    finally:
        _release_model(model, tokenizer)


if __name__ == "__main__":
    main()
