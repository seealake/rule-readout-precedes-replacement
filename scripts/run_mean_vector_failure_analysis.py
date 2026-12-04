"""Runner for explaining why constant mean-delta vectors fail on ruleswitch v2.2.

This bundle reuses the corrected Direction 3 train/test splits and reports the
requested six-part diagnostic package:

1. FV in-plane angle inside the late PCA rank-2 plane
2. flip-vs-angle scan inside that plane
3. per-sample delta variance and sign-heterogeneity statistics
4. FV in-plane / out-of-plane decomposition controls
5. norm-calibrated controls along the FV direction
6. constant-vs-per-sample causal progression comparisons
"""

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

from src.interventions.experiment_utils import (
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_DIRECTION3_BUNDLE = "results/direction3_linear_ceiling/20260412_093331"
DEFAULT_OUTPUT_ROOT = "runs/mean_vector_failure_analysis"
DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_ANGLES = list(range(0, 181, 15))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run constant mean-delta failure analysis")
    parser.add_argument("--direction3-bundle", default=DEFAULT_DIRECTION3_BUNDLE)
    parser.add_argument("--direction3-subdir", default="c3_1_rank_sweep")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--target-layer", type=int, default=23)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--angles", default=",".join(str(angle) for angle in DEFAULT_ANGLES))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.angles = "0,45,90,135,180"


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _parse_float_list(csv_text: str) -> list[float]:
    return [float(item.strip()) for item in csv_text.split(",") if item.strip()]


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


def _load_seed_dataset(seed_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    train_data = _load_json(seed_dir / "datasets" / "train_pool.json")
    test_data = _load_json(seed_dir / "datasets" / "test.json")
    split_meta = _load_json(seed_dir / "split_meta.json")
    direction3_summary = _load_json(seed_dir / "summary.json")
    return train_data, test_data, split_meta, direction3_summary


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    denom = float(np.linalg.norm(array))
    if denom <= 0:
        return np.zeros_like(array, dtype=np.float32)
    return (array / denom).astype(np.float32)


def _orthonormalize_rows(rows: np.ndarray) -> np.ndarray:
    array = np.asarray(rows, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    q, _ = np.linalg.qr(array.T)
    return q.T[: array.shape[0]].astype(np.float32)


def _project_rank_delta(true_diff: np.ndarray, basis_rows: np.ndarray) -> np.ndarray:
    basis = _orthonormalize_rows(basis_rows)
    return ((true_diff @ basis.T) @ basis).astype(np.float32)


def _compute_plane_projection(vector: np.ndarray, pc1: np.ndarray, pc2: np.ndarray) -> dict[str, Any]:
    vector = np.asarray(vector, dtype=np.float32)
    pc1 = _normalize_vector(pc1)
    pc2 = _normalize_vector(pc2)
    coord_1 = float(np.dot(vector, pc1))
    coord_2 = float(np.dot(vector, pc2))
    plane_norm = float(np.sqrt(coord_1 ** 2 + coord_2 ** 2))
    vector_norm = float(np.linalg.norm(vector))
    angle_deg = None
    direction = None
    if plane_norm > 0:
        raw_angle = np.degrees(np.arctan2(coord_2, coord_1))
        angle_deg = float(raw_angle if raw_angle >= 0 else raw_angle + 180.0)
        direction = _normalize_vector(coord_1 * pc1 + coord_2 * pc2)
    return {
        "coords": [coord_1, coord_2],
        "plane_projection_ratio": float((plane_norm / vector_norm) ** 2) if vector_norm > 0 else 0.0,
        "plane_angle_deg": angle_deg,
        "direction": direction,
    }


def _vector_subspace_overlap(vector: np.ndarray, basis: np.ndarray) -> dict[str, Any]:
    vector = np.asarray(vector, dtype=np.float32)
    basis = _orthonormalize_rows(basis)
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm <= 0:
        return {
            "projection_ratio": 0.0,
            "cosine_to_subspace": 0.0,
            "principal_angle_deg": 90.0,
        }
    projected = (vector @ basis.T) @ basis
    projected_norm = float(np.linalg.norm(projected))
    cosine = float(np.clip(projected_norm / vector_norm, 0.0, 1.0))
    return {
        "projection_ratio": float((projected_norm ** 2) / (vector_norm ** 2)),
        "cosine_to_subspace": cosine,
        "principal_angle_deg": float(np.degrees(np.arccos(cosine))),
    }


def _mean_pairwise_cosine(vectors: np.ndarray) -> float:
    normalized = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    safe = np.where(norms > 0, normalized / norms, 0.0)
    cosine = safe @ safe.T
    if cosine.shape[0] <= 1:
        return 0.0
    mask = ~np.eye(cosine.shape[0], dtype=bool)
    return float(np.mean(cosine[mask]))


def _coefficient_stats(coefficients: np.ndarray) -> dict[str, Any]:
    coeffs = np.asarray(coefficients, dtype=np.float64)
    mean = float(np.mean(coeffs)) if coeffs.size else 0.0
    std = float(np.std(coeffs)) if coeffs.size else 0.0
    mean_abs = float(np.mean(np.abs(coeffs))) if coeffs.size else 0.0
    cv = None
    if abs(mean) > 1e-8:
        cv = float(std / abs(mean))
    return {
        "mean": mean,
        "std": std,
        "mean_abs": mean_abs,
        "cv": cv,
        "positive_fraction": float(np.mean(coeffs > 0)) if coeffs.size else 0.0,
        "negative_fraction": float(np.mean(coeffs < 0)) if coeffs.size else 0.0,
    }


def _vector_metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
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


def _run_delta_metrics(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    target_layer: int,
    deltas: np.ndarray,
    eval_ctx: dict[str, Any],
) -> dict[str, Any]:
    metrics = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        dataset,
        layer_idx=target_layer,
        hook_point="resid_post",
        deltas=deltas.astype(np.float32),
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
    )
    return _vector_metric_summary(metrics)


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


def _plot_angle_scan(output_dir: Path, aggregated_rows: pd.DataFrame, per_seed_rows: pd.DataFrame, fv_angle_mean: float | None) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for seed, seed_df in per_seed_rows.groupby("seed"):
        ax.plot(seed_df["angle_deg"], seed_df["flip_to_cf_rate"], alpha=0.25, linewidth=1.2, label=f"seed {seed}")

    ax.plot(
        aggregated_rows["angle_deg"],
        aggregated_rows["seed_mean_flip_rate"],
        color="#1B4965",
        linewidth=2.5,
        marker="o",
        label="seed mean",
    )
    ax.fill_between(
        aggregated_rows["angle_deg"],
        aggregated_rows["seed_bootstrap95_low"],
        aggregated_rows["seed_bootstrap95_high"],
        color="#5FA8D3",
        alpha=0.2,
    )
    if fv_angle_mean is not None:
        ax.axvline(fv_angle_mean, color="#C44536", linestyle="--", linewidth=1.5, label="mean FV angle")

    ax.set_xlabel("angle inside PC1/PC2 plane (deg)")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title("FV wrong-axis analysis: per-sample projected delta scan")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / "angle_scan.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_decomposition_bar(output_dir: Path, labels: list[str], rates: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    colors = ["#1B4965", "#5B8E7D", "#C44536", "#CA7C4E", "#3A86FF", "#8338EC", "#2A9D8F", "#264653"]
    ax.bar(labels, rates, color=colors[: len(labels)])
    ax.set_ylabel("pooled flip_to_cf_rate")
    ax.set_title("FV decomposition and progression controls")
    ax.tick_params(axis="x", rotation=28)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "fv_plane_decomp_bar.png", dpi=180, bbox_inches="tight")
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

    seeds = _parse_int_list(args.seed_list)
    angles = _parse_float_list(args.angles)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    direction3_bundle = Path(args.direction3_bundle)
    model, tokenizer, model_config = load_model_from_config(args.model_config)

    try:
        per_seed_results: dict[int, dict[str, Any]] = {}
        progression_by_seed: dict[str, dict[int, dict[str, Any]]] = {
            key: {}
            for key in [
                "fv_constant",
                "fv_inplane_constant",
                "fv_outplane_constant",
                "fv_dir_plane_norm",
                "fv_dir_full_norm",
                "best_angle_constant",
                "rank2_oracle",
                "full_delta_oracle",
            ]
        }
        angle_scan_frames = []
        per_sample_stats = {}

        for seed in seeds:
            seed_dir = direction3_bundle / args.direction3_subdir / f"seed_{seed}"
            if not seed_dir.exists():
                raise FileNotFoundError(f"Missing Direction 3 seed directory: {seed_dir}")

            seed_output_dir = output_dir / f"seed_{seed}"
            seed_output_dir.mkdir(parents=True, exist_ok=True)
            train_data, test_data, split_meta, direction3_summary = _load_seed_dataset(seed_dir)

            train_base, train_cf = collect_paired_token_activations(
                model,
                tokenizer,
                train_data,
                layer_idx=args.target_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"seed {seed} train",
            )
            test_base, test_cf = collect_paired_token_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=args.target_layer,
                hook_point="resid_post",
                position_key="answer_start",
                desc_prefix=f"seed {seed} test",
            )
            train_diff = (train_cf - train_base).astype(np.float32)
            test_diff = (test_cf - test_base).astype(np.float32)

            baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            eval_ctx = {
                "baseline_outputs": baseline_outputs,
                "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
                "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
            }

            pca_info = compute_pca_basis(train_base, train_cf, rank=2)
            rank2_basis = _orthonormalize_rows(np.asarray(pca_info["Vt"][:2], dtype=np.float32))
            pc1 = rank2_basis[0]
            pc2 = rank2_basis[1]

            function_vector = np.mean(train_diff, axis=0).astype(np.float32)
            fv_dir = _normalize_vector(function_vector)
            fv_plane = _compute_plane_projection(function_vector, pc1, pc2)
            fv_inplane = np.zeros_like(function_vector, dtype=np.float32)
            if fv_plane["direction"] is not None:
                fv_inplane = _project_rank_delta(function_vector[None, :], rank2_basis)[0]
            fv_outplane = (function_vector - fv_inplane).astype(np.float32)
            plane_diff = _project_rank_delta(test_diff, rank2_basis)

            angle_rows = []
            best_angle = None
            best_angle_rate = -1.0
            best_direction = None
            for angle in angles:
                radians = np.radians(angle)
                direction = _normalize_vector(np.cos(radians) * pc1 + np.sin(radians) * pc2)
                metrics = _run_delta_metrics(
                    model,
                    tokenizer,
                    test_data,
                    target_layer=args.target_layer,
                    deltas=_project_rank_delta(test_diff, direction),
                    eval_ctx=eval_ctx,
                )
                angle_rows.append(
                    {
                        "seed": int(seed),
                        "angle_deg": float(angle),
                        **metrics,
                    }
                )
                if metrics["flip_to_cf_rate"] > best_angle_rate:
                    best_angle_rate = metrics["flip_to_cf_rate"]
                    best_angle = float(angle)
                    best_direction = direction

            if best_direction is None:
                raise RuntimeError("Angle scan did not produce any direction")

            mean_best_projected_train = np.mean(_project_rank_delta(train_diff, best_direction), axis=0).astype(np.float32)
            plane_norms = np.linalg.norm(plane_diff, axis=1).astype(np.float32)
            full_norms = np.linalg.norm(test_diff, axis=1).astype(np.float32)
            fv_norm_dir = fv_plane["direction"] if fv_plane["direction"] is not None else fv_dir
            fv_plane_dir = _normalize_vector(fv_norm_dir)

            progression_by_seed["fv_constant"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=np.repeat(function_vector[None, :], len(test_data), axis=0),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["fv_inplane_constant"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=np.repeat(fv_inplane[None, :], len(test_data), axis=0),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["fv_outplane_constant"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=np.repeat(fv_outplane[None, :], len(test_data), axis=0),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["fv_dir_plane_norm"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=(plane_norms[:, None] * fv_plane_dir[None, :]).astype(np.float32),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["fv_dir_full_norm"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=(full_norms[:, None] * fv_plane_dir[None, :]).astype(np.float32),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["best_angle_constant"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=np.repeat(mean_best_projected_train[None, :], len(test_data), axis=0),
                eval_ctx=eval_ctx,
            )
            progression_by_seed["rank2_oracle"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=plane_diff,
                eval_ctx=eval_ctx,
            )
            progression_by_seed["full_delta_oracle"][seed] = _run_delta_metrics(
                model,
                tokenizer,
                test_data,
                target_layer=args.target_layer,
                deltas=test_diff,
                eval_ctx=eval_ctx,
            )

            pc1_coeff = test_diff @ pc1
            pc2_coeff = test_diff @ pc2
            whole_residual_rate = float(direction3_summary["whole_residual"]["flip_to_cf_rate"])
            seed_stats = {
                "fv_norm": float(np.linalg.norm(function_vector)),
                "mean_sample_norm": float(np.mean(np.linalg.norm(test_diff, axis=1))),
                "fv_norm_over_mean_sample_norm": float(np.linalg.norm(function_vector) / (np.mean(np.linalg.norm(test_diff, axis=1)) + 1e-8)),
                "mean_pairwise_cosine": _mean_pairwise_cosine(test_diff),
                "pc1_coefficients": _coefficient_stats(pc1_coeff),
                "pc2_coefficients": _coefficient_stats(pc2_coeff),
                "test_plane_norm_mean": float(np.mean(plane_norms)),
                "test_full_norm_mean": float(np.mean(full_norms)),
                "whole_residual_flip_to_cf_rate": whole_residual_rate,
            }
            per_sample_stats[str(seed)] = seed_stats

            seed_result = {
                "seed": int(seed),
                "target_layer": int(args.target_layer),
                "split_meta": split_meta,
                "function_vector_norm": float(np.linalg.norm(function_vector)),
                "pca_explained_variance": pca_info["explained_variance"],
                "fv_direction_overlap_to_rank2": _vector_subspace_overlap(fv_dir, rank2_basis),
                "fv_plane_projection": {
                    "coords": fv_plane["coords"],
                    "plane_projection_ratio": fv_plane["plane_projection_ratio"],
                    "plane_angle_deg": fv_plane["plane_angle_deg"],
                },
                "best_angle_deg": best_angle,
                "best_angle_flip_to_cf_rate": best_angle_rate,
                "angle_scan": angle_rows,
                "sample_specificity_stats": seed_stats,
                "progression": {
                    key: progression_by_seed[key][seed]
                    for key in progression_by_seed
                },
            }
            per_seed_results[seed] = seed_result

            pd.DataFrame(angle_rows).to_csv(seed_output_dir / "angle_scan.csv", index=False)
            _save_json(seed_output_dir / "summary.json", seed_result)
            _save_json(seed_output_dir / "per_sample_stats.json", seed_stats)
            np.savez(
                seed_output_dir / "directions.npz",
                pc1=pc1,
                pc2=pc2,
                fv=function_vector,
                fv_dir=fv_dir,
                fv_inplane=fv_inplane,
                fv_outplane=fv_outplane,
                best_direction=best_direction,
            )
            angle_scan_frames.append(pd.DataFrame(angle_rows))

        aggregated_angle = []
        per_seed_angle_df = pd.concat(angle_scan_frames, ignore_index=True)
        for angle, angle_df in per_seed_angle_df.groupby("angle_deg"):
            seed_rates = angle_df["flip_to_cf_rate"].to_numpy(dtype=np.float64)
            ci = bootstrap_confidence_interval(seed_rates, n_boot=args.bootstrap_samples, seed=int(angle) + 17)
            aggregated_angle.append(
                {
                    "angle_deg": float(angle),
                    "seed_mean_flip_rate": float(seed_rates.mean()),
                    "seed_bootstrap95_low": float(ci["low"]),
                    "seed_bootstrap95_high": float(ci["high"]),
                }
            )
        aggregated_angle_df = pd.DataFrame(aggregated_angle).sort_values("angle_deg")
        aggregated_angle_df.to_csv(output_dir / "angle_scan_aggregate.csv", index=False)

        fv_angles = [per_seed_results[seed]["fv_plane_projection"]["plane_angle_deg"] for seed in seeds]
        fv_angle_mean = None if any(angle is None for angle in fv_angles) else float(np.mean(fv_angles))
        _plot_angle_scan(output_dir, aggregated_angle_df, per_seed_angle_df, fv_angle_mean)

        pooled_progression = {
            key: _pooled_rate_summary(metrics, bootstrap_samples=args.bootstrap_samples, seed_anchor=seed_idx + 101)
            for seed_idx, (key, metrics) in enumerate(progression_by_seed.items())
        }

        bar_labels = [
            "FV const",
            "FV in-plane",
            "FV out-plane",
            "FV dir + ||P2(D)||",
            "FV dir + ||D||",
            "best-angle const",
            "rank-2 oracle",
            "full D oracle",
        ]
        bar_rates = [
            pooled_progression["fv_constant"]["pooled_flip_rate"],
            pooled_progression["fv_inplane_constant"]["pooled_flip_rate"],
            pooled_progression["fv_outplane_constant"]["pooled_flip_rate"],
            pooled_progression["fv_dir_plane_norm"]["pooled_flip_rate"],
            pooled_progression["fv_dir_full_norm"]["pooled_flip_rate"],
            pooled_progression["best_angle_constant"]["pooled_flip_rate"],
            pooled_progression["rank2_oracle"]["pooled_flip_rate"],
            pooled_progression["full_delta_oracle"]["pooled_flip_rate"],
        ]
        _plot_decomposition_bar(output_dir, bar_labels, bar_rates)

        per_sample_aggregate = {
            "mean_fv_norm_over_mean_sample_norm": float(np.mean([per_sample_stats[str(seed)]["fv_norm_over_mean_sample_norm"] for seed in seeds])),
            "mean_pairwise_cosine_mean": float(np.mean([per_sample_stats[str(seed)]["mean_pairwise_cosine"] for seed in seeds])),
            "pc1_cv_values": [per_sample_stats[str(seed)]["pc1_coefficients"]["cv"] for seed in seeds],
            "pc2_cv_values": [per_sample_stats[str(seed)]["pc2_coefficients"]["cv"] for seed in seeds],
            "per_seed": per_sample_stats,
        }
        _save_json(output_dir / "per_sample_stats.json", per_sample_aggregate)

        summary = {
            "config": {
                "model_config": args.model_config,
                "target_layer": int(args.target_layer),
                "seeds": seeds,
                "angles": angles,
                "direction3_bundle": str(direction3_bundle),
                "direction3_subdir": args.direction3_subdir,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "fv_plane_angle_deg": {
                "per_seed": {str(seed): per_seed_results[seed]["fv_plane_projection"]["plane_angle_deg"] for seed in seeds},
                "mean": fv_angle_mean,
            },
            "fv_projection_to_rank2": {
                "per_seed": {str(seed): per_seed_results[seed]["fv_direction_overlap_to_rank2"]["projection_ratio"] for seed in seeds},
                "mean": float(np.mean([per_seed_results[seed]["fv_direction_overlap_to_rank2"]["projection_ratio"] for seed in seeds])),
            },
            "angle_scan": aggregated_angle,
            "progression": pooled_progression,
            "sample_specificity": per_sample_aggregate,
            "per_seed": per_seed_results,
        }
        _save_json(output_dir / "summary.json", summary)
    finally:
        _release_model(model, tokenizer)


if __name__ == "__main__":
    main()
