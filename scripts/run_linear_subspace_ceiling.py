"""Runner for linear subspace ceiling and predictor diagnostics.

Stages:
  C3-1. 4B dense high-rank linear sweep at the corrected answer-onset site.
  C3-2. 4B predictive comparison: low-rank linear vs full linear ridge vs MLP.
  C3-3. Conditional Qwen follow-up if 4B nonlinear predictors beat linear ridge.

Outputs:
  - per-seed and aggregate JSON summaries
  - aggregate rank/method CSVs and figures
  - paper-style summary table and complexity figure
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn as nn

from src.datasets.ruleswitch.generator import (
    estimate_unique_support_size,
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
from src.interventions.ridge_utils import (
    compute_standardization_stats,
    fit_standardized_ridge,
    standardize_features,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import (
    bootstrap_confidence_interval,
    mcnemar_exact,
    paired_bootstrap_mean_difference,
    paired_tost,
    wilson_score_interval,
)
from src.runtime import configure_hf_environment


DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_RANK_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
DEFAULT_MLP_HIDDEN_DIMS = [16, 64, 256]
DEFAULT_OUTPUT_ROOT = "runs/linear_subspace_ceiling"
DEFAULT_REFERENCE_QWEN_WHOLE_RATE = 0.8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run linear subspace ceiling diagnostics")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--task-version", default="v2.2")
    parser.add_argument("--prompt-variant", default="output")
    parser.add_argument("--template-variant", default="t1_current")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-pool-samples", type=int, default=1000)
    parser.add_argument("--predictor-train-samples", type=int, default=800)
    parser.add_argument("--val-samples", type=int, default=100)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--model-config-4b", default="gemma3_4b_it")
    parser.add_argument("--target-layer-4b", type=int, default=23)
    parser.add_argument("--batch-size-4b", type=int, default=8)
    parser.add_argument("--model-config-qwen", default="qwen25_3b_instruct")
    parser.add_argument("--target-layer-qwen", type=int, default=32)
    parser.add_argument("--batch-size-qwen", type=int, default=4)
    parser.add_argument(
        "--rank-grid",
        default=",".join(str(rank) for rank in DEFAULT_RANK_GRID),
        help="Dense rank grid for the 4B oracle linear sweep",
    )
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument(
        "--mlp-hidden-dims",
        default=",".join(str(hidden) for hidden in DEFAULT_MLP_HIDDEN_DIMS),
    )
    parser.add_argument("--mlp-epochs", type=int, default=100)
    parser.add_argument("--mlp-batch-size", type=int, default=64)
    parser.add_argument("--mlp-lr", type=float, default=1e-3)
    parser.add_argument("--mlp-patience", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--tost-margin", type=float, default=0.05)
    parser.add_argument(
        "--reference-12b-rank-suite",
        default="results/phase1_diagnostics/20260410_222052/b1_12b/rank_suite.json",
    )
    parser.add_argument(
        "--reference-12b-whole",
        default="results/phase4_related_work/20260411_full/step18_function_vector_vs_pca/gemma3_12b_it_layer_29.json",
    )
    parser.add_argument(
        "--reference-qwen-linear",
        default="results/phase2_diagnostics/20260411_034717/step10_qwen_representation/summary.json",
    )
    parser.add_argument(
        "--reference-qwen-whole-rate",
        type=float,
        default=DEFAULT_REFERENCE_QWEN_WHOLE_RATE,
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seeds = "42"
    args.train_pool_samples = 120
    args.predictor_train_samples = 80
    args.val_samples = 20
    args.test_samples = 20
    args.rank_grid = "1,2,4,8"
    args.mlp_hidden_dims = "16"
    args.bootstrap_samples = 1000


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


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _destandardize_features(features: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    return (features * stats["std"] + stats["mean"]).astype(np.float32)


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return ((true_diff @ basis.T) @ basis).astype(np.float32)


def _add_wilson(metric: dict[str, Any]) -> dict[str, Any]:
    result = dict(metric)
    successes = int(sum(1 for record in metric.get("sample_records", []) if record.get("is_valid", False) and record.get("flip_to_cf", False)))
    lower, upper = wilson_score_interval(successes, int(metric.get("n_total", 0)))
    result["flip_count"] = successes
    result["wilson95_low"] = lower
    result["wilson95_high"] = upper
    return result


def _split_predictor_train_val_indices(
    n_unique_total: int,
    train_samples: int,
    val_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if train_samples <= 0 or val_samples <= 0:
        raise ValueError("train_samples and val_samples must both be positive")
    if train_samples + val_samples > n_unique_total:
        raise ValueError(
            f"Invalid predictor split: train={train_samples}, val={val_samples}, unique_total={n_unique_total}"
        )
    rng = np.random.default_rng(seed + 17)
    indices = np.arange(n_unique_total)
    rng.shuffle(indices)
    val_idx = np.sort(indices[:val_samples])
    train_idx = np.sort(indices[val_samples : val_samples + train_samples])
    return train_idx, val_idx


def _build_master_split(
    *,
    task_version: str,
    split_seed: int,
    train_pool_samples: int,
    predictor_train_samples: int,
    val_samples: int,
    test_samples: int,
    prompt_variant: str,
    template_variant: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if predictor_train_samples + val_samples > train_pool_samples:
        raise ValueError(
            f"predictor train/val ({predictor_train_samples}+{val_samples}) exceeds train_pool_samples={train_pool_samples}"
        )
    capacity = estimate_unique_support_size(task_version)
    try:
        train_pool, test_data, split_meta = generate_disjoint_random_train_test(
            train_total_samples=train_pool_samples,
            test_samples=test_samples,
            split_seed=split_seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
    except ValueError as exc:
        message = str(exc)
        if "estimated support" not in message:
            raise
        unique_train_pool_samples = min(train_pool_samples, capacity - test_samples)
        required_unique_train = predictor_train_samples + val_samples
        if unique_train_pool_samples < required_unique_train:
            raise ValueError(
                "Direction 3 split is infeasible under the current support: "
                f"need at least {required_unique_train} unique train-pool items after holding out {test_samples} test samples, "
                f"but only {unique_train_pool_samples} are available"
            ) from exc
        unique_train_pool, test_data, split_meta = generate_disjoint_random_train_test(
            train_total_samples=unique_train_pool_samples,
            test_samples=test_samples,
            split_seed=split_seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        repeat_count = train_pool_samples - unique_train_pool_samples
        if repeat_count > 0:
            rng = np.random.default_rng(split_seed + 991)
            repeat_indices = rng.integers(0, unique_train_pool_samples, size=repeat_count)
            repeated = [copy.deepcopy(unique_train_pool[int(index)]) for index in repeat_indices]
            train_pool = unique_train_pool + repeated
        else:
            train_pool = unique_train_pool
        split_meta["mode"] = "disjoint_random_support_with_train_repeats"
        split_meta["fallback_reason"] = message
        split_meta["train_unique_pool_samples"] = int(unique_train_pool_samples)
        split_meta["train_repeated_samples"] = int(repeat_count)
    else:
        split_meta["train_unique_pool_samples"] = int(len(train_pool))
        split_meta["train_repeated_samples"] = 0
    split_meta["requested_train_pool_samples"] = int(train_pool_samples)
    split_meta["predictor_train_samples"] = int(predictor_train_samples)
    split_meta["val_samples"] = int(val_samples)
    split_meta["unused_pool_samples"] = int(train_pool_samples - predictor_train_samples - val_samples)
    split_meta["requested_test_samples"] = int(test_samples)
    split_meta["actual_train_pool_samples"] = int(len(train_pool))
    split_meta["actual_test_samples"] = int(len(test_data))
    return train_pool, test_data, split_meta


def _build_eval_context(model, tokenizer, dataset: list[dict[str, Any]], *, batch_size: int) -> dict[str, Any]:
    return {
        "baseline_outputs": generate_baseline_outputs(model, tokenizer, dataset, batch_size=batch_size),
        "gold_base_ids": compute_gold_token_ids(tokenizer, dataset, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, dataset, "cf_answer"),
    }


def _valid_flip_array(records: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    valid_pairs = [
        (int(record["sample_index"]), bool(record["flip_to_cf"]))
        for record in records
        if record.get("is_valid", False)
    ]
    valid_pairs.sort(key=lambda pair: pair[0])
    indices = [pair[0] for pair in valid_pairs]
    values = np.asarray([pair[1] for pair in valid_pairs], dtype=bool)
    return values, indices


def _align_flip_records(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    valid_a = {int(record["sample_index"]): bool(record["flip_to_cf"]) for record in records_a if record.get("is_valid", False)}
    valid_b = {int(record["sample_index"]): bool(record["flip_to_cf"]) for record in records_b if record.get("is_valid", False)}
    common = sorted(set(valid_a) & set(valid_b))
    if not common:
        raise ValueError("No aligned valid sample records found")
    arr_a = np.asarray([valid_a[index] for index in common], dtype=bool)
    arr_b = np.asarray([valid_b[index] for index in common], dtype=bool)
    return arr_a, arr_b, common


def _aggregate_seed_metrics(
    seed_metrics: dict[int, dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not seed_metrics:
        return {}

    per_seed_rows = []
    pooled = []
    total_valid = 0
    for split_seed, metric in sorted(seed_metrics.items()):
        values, _ = _valid_flip_array(metric.get("sample_records", []))
        pooled.extend(values.tolist())
        total_valid += int(values.size)
        per_seed_rows.append(
            {
                "seed": int(split_seed),
                "flip_to_cf_rate": float(metric["flip_to_cf_rate"]),
                "n_total": int(metric["n_total"]),
                "n_valid": int(metric["n_valid"]),
                "flip_count": int(sum(values.tolist())),
            }
        )

    pooled_array = np.asarray(pooled, dtype=np.float64)
    pooled_rate = float(np.mean(pooled_array)) if pooled_array.size else 0.0
    pooled_low, pooled_high = wilson_score_interval(int(np.sum(pooled_array)), int(pooled_array.size))
    seed_rates = np.asarray([row["flip_to_cf_rate"] for row in per_seed_rows], dtype=np.float64)
    seed_ci = bootstrap_confidence_interval(seed_rates, n_boot=n_boot, seed=seed)

    return {
        "pooled_flip_rate": pooled_rate,
        "pooled_flip_count": int(np.sum(pooled_array)),
        "pooled_n": int(pooled_array.size),
        "pooled_wilson95_low": pooled_low,
        "pooled_wilson95_high": pooled_high,
        "seed_mean_flip_rate": float(np.mean(seed_rates)) if seed_rates.size else 0.0,
        "seed_bootstrap95": seed_ci,
        "per_seed": per_seed_rows,
        "n_seeds": int(len(per_seed_rows)),
        "n_valid_total": total_valid,
    }


def _compare_seed_metrics(
    seed_metrics_a: dict[int, dict[str, Any]],
    seed_metrics_b: dict[int, dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
    tost_margin: float,
) -> dict[str, Any]:
    common_seeds = sorted(set(seed_metrics_a) & set(seed_metrics_b))
    if not common_seeds:
        raise ValueError("No common seeds available for paired comparison")

    pooled_a = []
    pooled_b = []
    per_seed_rows = []
    for split_seed in common_seeds:
        arr_a, arr_b, common = _align_flip_records(
            seed_metrics_a[split_seed]["sample_records"],
            seed_metrics_b[split_seed]["sample_records"],
        )
        pooled_a.append(arr_a)
        pooled_b.append(arr_b)
        per_seed_rows.append(
            {
                "seed": int(split_seed),
                "mean_diff": float(np.mean(arr_b.astype(np.float64) - arr_a.astype(np.float64))),
                "n_common": int(len(common)),
            }
        )

    aligned_a = np.concatenate(pooled_a)
    aligned_b = np.concatenate(pooled_b)
    bootstrap = paired_bootstrap_mean_difference(aligned_a, aligned_b, n_boot=n_boot, seed=seed)
    mcnemar = mcnemar_exact(aligned_a, aligned_b)
    tost = paired_tost(aligned_a, aligned_b, margin=tost_margin)
    return {
        "n_common": int(aligned_a.size),
        "bootstrap": bootstrap,
        "mcnemar": mcnemar,
        "tost": tost,
        "per_seed": per_seed_rows,
    }


class _DirectDeltaMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def _fit_pca_rank2_predictor(
    train_base: np.ndarray,
    train_delta: np.ndarray,
    val_base: np.ndarray,
    val_delta: np.ndarray,
    *,
    alpha: float,
) -> dict[str, Any]:
    pca_info = compute_pca_basis(np.zeros_like(train_delta), train_delta, rank=2)
    basis = pca_info["Vt"][:2].astype(np.float32)

    input_stats = compute_standardization_stats(train_base)
    x_train = standardize_features(train_base, input_stats)
    x_val = standardize_features(val_base, input_stats)

    z_train = (train_delta @ basis.T).astype(np.float32)
    z_val = (val_delta @ basis.T).astype(np.float32)
    target_stats = compute_standardization_stats(z_train)
    z_train_std = standardize_features(z_train, target_stats)
    z_val_std = standardize_features(z_val, target_stats)

    ridge, val_metrics = fit_standardized_ridge(x_train, z_train_std, x_val, z_val_std, alpha=alpha)
    z_pred_val = _destandardize_features(ridge.predict(x_val).astype(np.float32), target_stats)
    delta_pred_val = (z_pred_val @ basis).astype(np.float32)
    val_delta_mse = float(np.mean((delta_pred_val - val_delta) ** 2))

    return {
        "kind": "pca_rank2",
        "model": ridge,
        "input_stats": input_stats,
        "target_stats": target_stats,
        "basis": basis,
        "summary": {
            "val_coord_mse": float(val_metrics["val_mse"]),
            "val_coord_cosine": float(val_metrics["val_cosine"]),
            "val_delta_mse": val_delta_mse,
            "explained_variance": [float(value) for value in pca_info["explained_variance"][:2]],
        },
    }


def _fit_linear_ridge_predictor(
    train_base: np.ndarray,
    train_delta: np.ndarray,
    val_base: np.ndarray,
    val_delta: np.ndarray,
    *,
    alpha: float,
) -> dict[str, Any]:
    input_stats = compute_standardization_stats(train_base)
    target_stats = compute_standardization_stats(train_delta)
    x_train = standardize_features(train_base, input_stats)
    x_val = standardize_features(val_base, input_stats)
    y_train = standardize_features(train_delta, target_stats)
    y_val = standardize_features(val_delta, target_stats)

    ridge, val_metrics = fit_standardized_ridge(x_train, y_train, x_val, y_val, alpha=alpha)
    y_pred_val = _destandardize_features(ridge.predict(x_val).astype(np.float32), target_stats)
    val_delta_mse = float(np.mean((y_pred_val - val_delta) ** 2))

    return {
        "kind": "linear_ridge",
        "model": ridge,
        "input_stats": input_stats,
        "target_stats": target_stats,
        "summary": {
            "val_target_mse": float(val_metrics["val_mse"]),
            "val_target_cosine": float(val_metrics["val_cosine"]),
            "val_delta_mse": val_delta_mse,
        },
    }


def _fit_direct_delta_mlp(
    train_base: np.ndarray,
    train_delta: np.ndarray,
    val_base: np.ndarray,
    val_delta: np.ndarray,
    *,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    reg_alpha: float,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    input_stats = compute_standardization_stats(train_base)
    target_stats = compute_standardization_stats(train_delta)
    x_train = standardize_features(train_base, input_stats)
    x_val = standardize_features(val_base, input_stats)
    y_train = standardize_features(train_delta, target_stats)
    y_val = standardize_features(val_delta, target_stats)

    model = _DirectDeltaMLP(x_train.shape[1], hidden_dim, y_train.shape[1]).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
    n_train = int(x_train_tensor.shape[0])

    best_state = None
    best_val_loss = float("inf")
    patience_left = patience
    train_curve: list[float] = []
    val_curve: list[float] = []

    for _ in range(epochs):
        model.train()
        permutation = rng.permutation(n_train)
        batch_losses = []
        for start in range(0, n_train, batch_size):
            batch_ids = permutation[start : start + batch_size]
            inputs = x_train_tensor[batch_ids]
            targets = y_train_tensor[batch_ids]
            predictions = model(inputs)
            mse = loss_fn(predictions, targets)
            mean_l2 = torch.stack([parameter.pow(2).mean() for parameter in model.parameters()]).mean()
            loss = mse + (reg_alpha / max(n_train, 1)) * mean_l2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(mse.item()))

        model.eval()
        with torch.no_grad():
            val_predictions = model(x_val_tensor)
            val_loss = float(loss_fn(val_predictions, y_val_tensor).item())

        train_curve.append(float(np.mean(batch_losses)) if batch_losses else 0.0)
        val_curve.append(val_loss)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        y_pred_val_std = model(x_val_tensor).cpu().numpy().astype(np.float32)
    y_pred_val = _destandardize_features(y_pred_val_std, target_stats)
    val_delta_mse = float(np.mean((y_pred_val - val_delta) ** 2))

    return {
        "kind": "mlp",
        "model": model,
        "hidden_dim": int(hidden_dim),
        "input_stats": input_stats,
        "target_stats": target_stats,
        "summary": {
            "hidden_dim": int(hidden_dim),
            "best_val_loss": best_val_loss,
            "epochs_run": len(train_curve),
            "train_curve": train_curve,
            "val_curve": val_curve,
            "val_delta_mse": val_delta_mse,
        },
    }


def _predict_deltas(bundle: dict[str, Any], base_acts: np.ndarray) -> np.ndarray:
    inputs = standardize_features(base_acts, bundle["input_stats"])
    kind = bundle["kind"]
    if kind in {"pca_rank2", "linear_ridge"}:
        predicted_std = bundle["model"].predict(inputs).astype(np.float32)
    elif kind == "mlp":
        with torch.no_grad():
            predicted_std = bundle["model"](torch.tensor(inputs, dtype=torch.float32)).cpu().numpy().astype(np.float32)
    else:
        raise ValueError(f"Unknown predictor kind: {kind}")

    predicted = _destandardize_features(predicted_std, bundle["target_stats"])
    if kind == "pca_rank2":
        return (predicted @ bundle["basis"]).astype(np.float32)
    return predicted.astype(np.float32)


def _prepare_seed_context(
    model,
    tokenizer,
    *,
    split_seed: int,
    train_pool_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    split_meta: dict[str, Any],
    target_layer: int,
    batch_size: int,
    predictor_train_samples: int,
    val_samples: int,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir = output_dir / "datasets"
    _save_json(datasets_dir / "train_pool.json", train_pool_data)
    _save_json(datasets_dir / "test.json", test_data)
    _save_json(output_dir / "split_meta.json", split_meta)

    train_pool_base, train_pool_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_pool_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Seed {split_seed} train-pool L{target_layer}",
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Seed {split_seed} test L{target_layer}",
    )

    eval_context = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)
    whole_sources = cache_sequence_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        prompt_key="cf_prompt",
        desc=f"Seed {split_seed} whole cache L{target_layer}",
    )
    whole_residual = run_answer_onset_window_patching(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        source_sequences=whole_sources,
        source_prompt_key="cf_prompt",
        baseline_outputs=eval_context["baseline_outputs"],
        gold_base_ids=eval_context["gold_base_ids"],
        gold_cf_ids=eval_context["gold_cf_ids"],
        return_records=True,
    )
    whole_residual = _add_wilson(whole_residual)
    del whole_sources
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    unique_train_pool_samples = int(split_meta.get("train_unique_pool_samples", len(train_pool_data)))
    train_indices, val_indices = _split_predictor_train_val_indices(
        unique_train_pool_samples,
        predictor_train_samples,
        val_samples,
        split_seed,
    )
    split_summary = {
        "seed": int(split_seed),
        "target_layer": int(target_layer),
        "train_pool_size": int(len(train_pool_data)),
        "train_unique_pool_size": unique_train_pool_samples,
        "train_repeated_samples": int(split_meta.get("train_repeated_samples", 0)),
        "train_size": int(train_indices.size),
        "val_size": int(val_indices.size),
        "unused_pool_samples": int(len(train_pool_data) - train_indices.size - val_indices.size),
        "test_size": int(len(test_data)),
        "train_indices": train_indices.tolist(),
        "val_indices": val_indices.tolist(),
    }
    _save_json(output_dir / "seed_context_summary.json", split_summary)

    return {
        "seed": int(split_seed),
        "target_layer": int(target_layer),
        "train_pool_data": train_pool_data,
        "test_data": test_data,
        "split_meta": split_meta,
        "train_pool_base": train_pool_base.astype(np.float32),
        "train_pool_cf": train_pool_cf.astype(np.float32),
        "test_base": test_base.astype(np.float32),
        "test_cf": test_cf.astype(np.float32),
        "eval_context": eval_context,
        "whole_residual": whole_residual,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "output_dir": str(output_dir),
    }


def _run_c31_seed(
    model,
    tokenizer,
    seed_context: dict[str, Any],
    *,
    requested_ranks: list[int],
    output_dir: Path,
    tost_margin: float,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_pool_base = seed_context["train_pool_base"]
    train_pool_cf = seed_context["train_pool_cf"]
    test_base = seed_context["test_base"]
    test_cf = seed_context["test_cf"]
    eval_context = seed_context["eval_context"]
    test_data = seed_context["test_data"]
    target_layer = int(seed_context["target_layer"])

    pca_info = compute_pca_basis(train_pool_base, train_pool_cf, rank=max(requested_ranks))
    basis = pca_info["Vt"]
    available_ranks = [rank for rank in requested_ranks if rank <= basis.shape[0]]
    if not available_ranks:
        raise ValueError(f"No requested ranks available at L{target_layer}")

    true_diff_test = (test_cf - test_base).astype(np.float32)
    rank_results: dict[str, Any] = {}
    rank_rows = []
    for rank in available_ranks:
        metrics = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff_test, basis[:rank]),
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            return_records=True,
        )
        metrics = _add_wilson(metrics)
        rank_results[f"rank_{rank}"] = metrics
        rank_rows.append(
            {
                "rank": int(rank),
                "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                "flip_count": int(metrics["flip_count"]),
                "n_total": int(metrics["n_total"]),
                "wilson95_low": float(metrics["wilson95_low"]),
                "wilson95_high": float(metrics["wilson95_high"]),
            }
        )

    flip_map = {rank: float(rank_results[f"rank_{rank}"]["flip_to_cf_rate"]) for rank in available_ranks}
    max_rate = max(flip_map.values())
    best_observed_rank = min(rank for rank, rate in flip_map.items() if np.isclose(rate, max_rate))

    adjacent_tost_rows = []
    for lower_rank, higher_rank in zip(available_ranks[:-1], available_ranks[1:]):
        arr_lower, arr_higher, common = _align_flip_records(
            rank_results[f"rank_{lower_rank}"]["sample_records"],
            rank_results[f"rank_{higher_rank}"]["sample_records"],
        )
        tost = paired_tost(arr_lower, arr_higher, margin=tost_margin)
        adjacent_tost_rows.append(
            {
                "lower_rank": int(lower_rank),
                "higher_rank": int(higher_rank),
                "n_common": int(len(common)),
                "tost": tost,
            }
        )

    saturation_rank = None
    for index, rank in enumerate(available_ranks[:-1]):
        trailing = adjacent_tost_rows[index:]
        if trailing and all(row["tost"]["equivalent"] for row in trailing):
            saturation_rank = int(rank)
            break

    rank_frame = pd.DataFrame(rank_rows).sort_values("rank")
    rank_frame.to_csv(output_dir / "rank_rows.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    yerr = np.vstack([
        rank_frame["flip_to_cf_rate"] - rank_frame["wilson95_low"],
        rank_frame["wilson95_high"] - rank_frame["flip_to_cf_rate"],
    ])
    ax.errorbar(rank_frame["rank"], rank_frame["flip_to_cf_rate"], yerr=yerr, fmt="o-", color="#124559", capsize=3)
    ax.axhline(seed_context["whole_residual"]["flip_to_cf_rate"], color="#C44536", linestyle="--", linewidth=1.5)
    ax.axvline(best_observed_rank, color="#5C677D", linestyle=":", linewidth=1.3)
    if saturation_rank is not None:
        ax.axvline(saturation_rank, color="#D4A373", linestyle="-.", linewidth=1.3)
    ax.set_xlabel("Rank")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title(f"Seed {seed_context['seed']} oracle rank sweep at L{target_layer}")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "rank_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "seed": int(seed_context["seed"]),
        "target_layer": int(target_layer),
        "requested_ranks": requested_ranks,
        "available_ranks": available_ranks,
        "whole_residual": seed_context["whole_residual"],
        "rank_results": rank_results,
        "rank_rows": rank_rows,
        "explained_variance": [float(value) for value in pca_info["explained_variance"][: max(available_ranks)]],
        "best_observed_rank": int(best_observed_rank),
        "saturation_rank_tost": saturation_rank,
        "adjacent_tost_rows": adjacent_tost_rows,
        "plot_path": str(output_dir / "rank_curve.png"),
    }
    _save_json(output_dir / "summary.json", summary)
    return summary


def _aggregate_c31(
    c31_seed_results: dict[int, dict[str, Any]],
    *,
    output_dir: Path,
    n_boot: int,
    tost_margin: float,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    available_ranks = c31_seed_results[next(iter(c31_seed_results))]["available_ranks"]
    aggregate_rows = []
    aggregate_rank_metrics: dict[str, Any] = {}

    for rank in available_ranks:
        rank_seed_metrics = {
            split_seed: seed_result["rank_results"][f"rank_{rank}"]
            for split_seed, seed_result in c31_seed_results.items()
        }
        aggregate = _aggregate_seed_metrics(rank_seed_metrics, n_boot=n_boot, seed=rank)
        aggregate_rank_metrics[f"rank_{rank}"] = aggregate
        aggregate_rows.append(
            {
                "rank": int(rank),
                "pooled_flip_rate": float(aggregate["pooled_flip_rate"]),
                "pooled_wilson95_low": float(aggregate["pooled_wilson95_low"]),
                "pooled_wilson95_high": float(aggregate["pooled_wilson95_high"]),
                "seed_mean_flip_rate": float(aggregate["seed_mean_flip_rate"]),
            }
        )

    whole_seed_metrics = {split_seed: seed_result["whole_residual"] for split_seed, seed_result in c31_seed_results.items()}
    whole_aggregate = _aggregate_seed_metrics(whole_seed_metrics, n_boot=n_boot, seed=0)

    rate_map = {rank: float(aggregate_rank_metrics[f"rank_{rank}"]["pooled_flip_rate"]) for rank in available_ranks}
    max_rate = max(rate_map.values())
    best_rank = min(rank for rank, rate in rate_map.items() if np.isclose(rate, max_rate))
    best_seed_metrics = {
        split_seed: seed_result["rank_results"][f"rank_{best_rank}"]
        for split_seed, seed_result in c31_seed_results.items()
    }
    best_vs_whole = _compare_seed_metrics(best_seed_metrics, whole_seed_metrics, n_boot=n_boot, seed=101, tost_margin=tost_margin)

    adjacent_rows = []
    for lower_rank, higher_rank in zip(available_ranks[:-1], available_ranks[1:]):
        lower_seed_metrics = {
            split_seed: seed_result["rank_results"][f"rank_{lower_rank}"]
            for split_seed, seed_result in c31_seed_results.items()
        }
        higher_seed_metrics = {
            split_seed: seed_result["rank_results"][f"rank_{higher_rank}"]
            for split_seed, seed_result in c31_seed_results.items()
        }
        comparison = _compare_seed_metrics(lower_seed_metrics, higher_seed_metrics, n_boot=n_boot, seed=lower_rank * 100 + higher_rank, tost_margin=tost_margin)
        adjacent_rows.append(
            {
                "lower_rank": int(lower_rank),
                "higher_rank": int(higher_rank),
                "comparison": comparison,
            }
        )

    saturation_rank = None
    for index, rank in enumerate(available_ranks[:-1]):
        trailing = adjacent_rows[index:]
        if trailing and all(row["comparison"]["tost"]["equivalent"] for row in trailing):
            saturation_rank = int(rank)
            break

    whole_rate = float(whole_aggregate["pooled_flip_rate"])
    linear_rate = float(aggregate_rank_metrics[f"rank_{best_rank}"]["pooled_flip_rate"])
    linear_fraction = linear_rate / whole_rate if whole_rate > 0 else 0.0
    nonlinear_gap_significant = bool(best_vs_whole["bootstrap"]["low"] > 0.0)
    if not nonlinear_gap_significant:
        adjudication = "fully_linear_with_enough_dimensions"
    elif saturation_rank is not None and saturation_rank <= 4:
        adjudication = "hard_low_linear_ceiling"
    elif best_rank >= 24 or linear_fraction >= 0.6:
        adjudication = "medium_rank_linear_bottleneck"
    else:
        adjudication = "hard_low_linear_ceiling"

    aggregate_frame = pd.DataFrame(aggregate_rows).sort_values("rank")
    aggregate_frame.to_csv(output_dir / "aggregate_rank_rows.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    yerr = np.vstack([
        aggregate_frame["pooled_flip_rate"] - aggregate_frame["pooled_wilson95_low"],
        aggregate_frame["pooled_wilson95_high"] - aggregate_frame["pooled_flip_rate"],
    ])
    ax.errorbar(aggregate_frame["rank"], aggregate_frame["pooled_flip_rate"], yerr=yerr, fmt="o-", color="#0B6E4F", capsize=3)
    ax.axhline(whole_rate, color="#C44536", linestyle="--", linewidth=1.5, label=f"whole residual={whole_rate:.3f}")
    ax.axvline(best_rank, color="#5C677D", linestyle=":", linewidth=1.3, label=f"best rank={best_rank}")
    if saturation_rank is not None:
        ax.axvline(saturation_rank, color="#D4A373", linestyle="-.", linewidth=1.3, label=f"saturation={saturation_rank}")
    ax.set_xlabel("Rank")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title("C3-1 aggregate oracle linear sweep at 4B L23")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / "aggregate_rank_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "available_ranks": available_ranks,
        "aggregate_rank_metrics": aggregate_rank_metrics,
        "whole_residual": whole_aggregate,
        "aggregate_rows": aggregate_rows,
        "best_rank": int(best_rank),
        "best_rank_rate": linear_rate,
        "saturation_rank_tost": saturation_rank,
        "best_rank_vs_whole": best_vs_whole,
        "linear_explained_fraction": linear_fraction,
        "nonlinear_gap_significant": nonlinear_gap_significant,
        "should_run_c32": nonlinear_gap_significant,
        "adjudication": adjudication,
        "adjacent_rank_comparisons": adjacent_rows,
        "plot_path": str(output_dir / "aggregate_rank_curve.png"),
    }
    _save_json(output_dir / "summary.json", summary)
    return summary


def _run_predictive_methods_seed(
    model,
    tokenizer,
    seed_context: dict[str, Any],
    *,
    method_specs: list[dict[str, Any]],
    batch_size: int,
    alpha: float,
    mlp_epochs: int,
    mlp_batch_size: int,
    mlp_lr: float,
    mlp_patience: int,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_idx = seed_context["train_indices"]
    val_idx = seed_context["val_indices"]
    pool_base = seed_context["train_pool_base"]
    pool_cf = seed_context["train_pool_cf"]
    test_base = seed_context["test_base"]
    test_cf = seed_context["test_cf"]
    test_data = seed_context["test_data"]
    eval_context = seed_context["eval_context"]
    target_layer = int(seed_context["target_layer"])
    split_seed = int(seed_context["seed"])

    train_base = pool_base[train_idx]
    val_base = pool_base[val_idx]
    train_delta = (pool_cf[train_idx] - pool_base[train_idx]).astype(np.float32)
    val_delta = (pool_cf[val_idx] - pool_base[val_idx]).astype(np.float32)
    test_delta = (test_cf - test_base).astype(np.float32)

    method_results: dict[str, Any] = {}
    training_summaries: dict[str, Any] = {}

    for spec in method_specs:
        method_name = str(spec["name"])
        if spec["kind"] == "pca_rank2":
            bundle = _fit_pca_rank2_predictor(train_base, train_delta, val_base, val_delta, alpha=alpha)
        elif spec["kind"] == "linear_ridge":
            bundle = _fit_linear_ridge_predictor(train_base, train_delta, val_base, val_delta, alpha=alpha)
        elif spec["kind"] == "mlp":
            bundle = _fit_direct_delta_mlp(
                train_base,
                train_delta,
                val_base,
                val_delta,
                hidden_dim=int(spec["hidden_dim"]),
                epochs=mlp_epochs,
                batch_size=mlp_batch_size,
                lr=mlp_lr,
                patience=mlp_patience,
                reg_alpha=alpha,
                seed=split_seed + int(spec["hidden_dim"]),
            )
        else:
            raise ValueError(f"Unknown method spec: {spec}")

        predicted_test_delta = _predict_deltas(bundle, test_base)
        predicted_val_delta = _predict_deltas(bundle, val_base)

        metrics = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=predicted_test_delta,
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            return_records=True,
        )
        metrics = _add_wilson(metrics)
        metrics["prediction_summary"] = {
            **bundle["summary"],
            "test_delta_mse": float(np.mean((predicted_test_delta - test_delta) ** 2)),
            "val_delta_mse_recomputed": float(np.mean((predicted_val_delta - val_delta) ** 2)),
        }

        method_results[method_name] = metrics
        training_summaries[method_name] = bundle["summary"]

    summary = {
        "seed": split_seed,
        "target_layer": target_layer,
        "batch_size": int(batch_size),
        "methods": method_results,
        "training_summaries": training_summaries,
        "whole_residual": seed_context["whole_residual"],
    }
    _save_json(output_dir / "summary.json", summary)
    return summary


def _aggregate_method_family(
    seed_summaries: dict[int, dict[str, Any]],
    *,
    method_names: list[str],
    whole_seed_metrics: dict[int, dict[str, Any]],
    n_boot: int,
    tost_margin: float,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_methods: dict[str, Any] = {}
    for method_name in method_names:
        method_seed_metrics = {
            split_seed: summary["methods"][method_name]
            for split_seed, summary in seed_summaries.items()
            if method_name in summary["methods"]
        }
        aggregate_methods[method_name] = _aggregate_seed_metrics(method_seed_metrics, n_boot=n_boot, seed=len(method_name) * 13)

    comparisons: dict[str, Any] = {}
    if "linear_ridge" in aggregate_methods and "mlp_hidden_16" in aggregate_methods:
        comparisons["mlp_hidden_16_vs_linear_ridge"] = _compare_seed_metrics(
            {split_seed: summary["methods"]["linear_ridge"] for split_seed, summary in seed_summaries.items()},
            {split_seed: summary["methods"]["mlp_hidden_16"] for split_seed, summary in seed_summaries.items()},
            n_boot=n_boot,
            seed=216,
            tost_margin=tost_margin,
        )
    if "linear_ridge" in aggregate_methods and "mlp_hidden_64" in aggregate_methods:
        comparisons["mlp_hidden_64_vs_linear_ridge"] = _compare_seed_metrics(
            {split_seed: summary["methods"]["linear_ridge"] for split_seed, summary in seed_summaries.items()},
            {split_seed: summary["methods"]["mlp_hidden_64"] for split_seed, summary in seed_summaries.items()},
            n_boot=n_boot,
            seed=264,
            tost_margin=tost_margin,
        )
    if "linear_ridge" in aggregate_methods and "mlp_hidden_256" in aggregate_methods:
        comparisons["mlp_hidden_256_vs_linear_ridge"] = _compare_seed_metrics(
            {split_seed: summary["methods"]["linear_ridge"] for split_seed, summary in seed_summaries.items()},
            {split_seed: summary["methods"]["mlp_hidden_256"] for split_seed, summary in seed_summaries.items()},
            n_boot=n_boot,
            seed=256,
            tost_margin=tost_margin,
        )

    mlp_methods = [name for name in method_names if name.startswith("mlp_hidden_")]
    best_mlp_method = None
    if mlp_methods:
        best_mlp_method = max(mlp_methods, key=lambda name: aggregate_methods[name]["pooled_flip_rate"])

    best_mlp_vs_whole = None
    if best_mlp_method is not None:
        best_mlp_vs_whole = _compare_seed_metrics(
            {split_seed: summary["methods"][best_mlp_method] for split_seed, summary in seed_summaries.items()},
            whole_seed_metrics,
            n_boot=n_boot,
            seed=999,
            tost_margin=tost_margin,
        )

    should_run_extended_mlp = False
    mlp16_comparison = comparisons.get("mlp_hidden_16_vs_linear_ridge")
    if mlp16_comparison is not None:
        should_run_extended_mlp = bool(mlp16_comparison["bootstrap"]["low"] > 0.0)

    trigger_qwen = False
    for key in ["mlp_hidden_16_vs_linear_ridge", "mlp_hidden_64_vs_linear_ridge"]:
        comparison = comparisons.get(key)
        if comparison is not None and comparison["bootstrap"]["low"] > 0.0:
            trigger_qwen = True
            break

    method_rows = []
    for method_name in method_names:
        aggregate = aggregate_methods.get(method_name)
        if not aggregate:
            continue
        method_rows.append(
            {
                "method": method_name,
                "pooled_flip_rate": float(aggregate["pooled_flip_rate"]),
                "pooled_wilson95_low": float(aggregate["pooled_wilson95_low"]),
                "pooled_wilson95_high": float(aggregate["pooled_wilson95_high"]),
            }
        )
    method_frame = pd.DataFrame(method_rows)
    if not method_frame.empty:
        method_frame.to_csv(output_dir / "aggregate_method_rows.csv", index=False)

        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        ax.bar(
            method_frame["method"],
            method_frame["pooled_flip_rate"],
            color=["#33658A", "#758E4F", "#C44536", "#E09F3E", "#9A348E"][: len(method_frame)],
        )
        ax.errorbar(
            method_frame["method"],
            method_frame["pooled_flip_rate"],
            yerr=np.vstack([
                method_frame["pooled_flip_rate"] - method_frame["pooled_wilson95_low"],
                method_frame["pooled_wilson95_high"] - method_frame["pooled_flip_rate"],
            ]),
            fmt="none",
            ecolor="#1F1F1F",
            capsize=3,
            linewidth=1.0,
        )
        ax.set_ylim(0.0, max(1.0, float(method_frame["pooled_wilson95_high"].max()) + 0.05))
        ax.set_ylabel("flip_to_cf_rate")
        ax.set_title(output_dir.name.replace("_", " "))
        ax.grid(True, axis="y", alpha=0.2)
        ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        fig.savefig(output_dir / "aggregate_method_rates.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "method_names": method_names,
        "aggregate_methods": aggregate_methods,
        "comparisons": comparisons,
        "best_mlp_method": best_mlp_method,
        "best_mlp_vs_whole": best_mlp_vs_whole,
        "should_run_extended_mlp": should_run_extended_mlp,
        "trigger_qwen_followup": trigger_qwen,
        "csv_path": str(output_dir / "aggregate_method_rows.csv") if method_rows else None,
        "plot_path": str(output_dir / "aggregate_method_rates.png") if method_rows else None,
    }
    _save_json(output_dir / "summary.json", summary)
    return summary


def _load_reference_rows(args: argparse.Namespace) -> dict[str, Any]:
    twelve_b_rank = _load_json(Path(args.reference_12b_rank_suite))
    twelve_b_whole = _load_json(Path(args.reference_12b_whole))
    qwen_linear = _load_json(Path(args.reference_qwen_linear))

    twelve_b_rates = {
        int(key.split("_")[1]): float(value["flip_to_cf_rate"])
        for key, value in twelve_b_rank["rank_results"].items()
    }
    twelve_b_best_rank = min(rank for rank, rate in twelve_b_rates.items() if np.isclose(rate, max(twelve_b_rates.values())))
    twelve_b_best_rate = float(twelve_b_rates[twelve_b_best_rank])
    twelve_b_pca_rank2 = float(twelve_b_whole["pca_rank2"]["flip_to_cf_rate"])
    twelve_b_whole_rate = float(twelve_b_whole["whole_residual"]["flip_to_cf_rate"])

    qwen_linear_rates = {
        int(key.split("_")[1]): float(value["flip_to_cf_rate"])
        for key, value in qwen_linear["pca_high_rank"].items()
    }
    qwen_best_rank = max(qwen_linear_rates, key=lambda rank: rank)
    qwen_best_rate = float(max(qwen_linear_rates.values()))

    return {
        "gemma3_12b_it": {
            "model": "gemma3_12b_it",
            "layer": 29,
            "linear_ceiling_rate": twelve_b_best_rate,
            "linear_best_rank": int(twelve_b_best_rank),
            "linear_saturation_rank": 7,
            "low_rank_linear_rate": twelve_b_pca_rank2,
            "whole_residual_rate": twelve_b_whole_rate,
            "mlp_ceiling_rate": None,
        },
        "qwen25_3b_instruct": {
            "model": "qwen25_3b_instruct",
            "layer": 32,
            "linear_ceiling_rate": qwen_best_rate,
            "linear_best_rank": int(qwen_best_rank),
            "linear_saturation_rank": None,
            "low_rank_linear_rate": 0.0,
            "whole_residual_rate": float(args.reference_qwen_whole_rate),
            "mlp_ceiling_rate": None,
        },
    }


def _format_rate(rate: float | None) -> str:
    if rate is None:
        return "NA"
    return f"{100.0 * rate:.1f}%"


def _build_paper_table(
    *,
    args: argparse.Namespace,
    c31_summary: dict[str, Any],
    c32_summary: dict[str, Any] | None,
    qwen_summary: dict[str, Any] | None,
    references: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    four_b_whole = float(c31_summary["whole_residual"]["pooled_flip_rate"])
    four_b_linear = float(c31_summary["best_rank_rate"])
    four_b_mlp_rate = None
    four_b_mlp_method = None
    four_b_low_rank_predictor = None
    four_b_linear_ridge = None
    if c32_summary:
        if "pca_rank2" in c32_summary["aggregate_methods"]:
            four_b_low_rank_predictor = float(c32_summary["aggregate_methods"]["pca_rank2"]["pooled_flip_rate"])
        if "linear_ridge" in c32_summary["aggregate_methods"]:
            four_b_linear_ridge = float(c32_summary["aggregate_methods"]["linear_ridge"]["pooled_flip_rate"])
        best_mlp_method = c32_summary.get("best_mlp_method")
        if best_mlp_method is not None:
            four_b_mlp_method = best_mlp_method
            four_b_mlp_rate = float(c32_summary["aggregate_methods"][best_mlp_method]["pooled_flip_rate"])

    qwen_row = references["qwen25_3b_instruct"].copy()
    qwen_linear_ridge = None
    qwen_low_rank = qwen_row["low_rank_linear_rate"]
    if qwen_summary:
        qwen_row["whole_residual_rate"] = float(qwen_summary["whole_residual"]["pooled_flip_rate"])
        if "linear_ridge" in qwen_summary["aggregate_methods"]:
            qwen_linear_ridge = float(qwen_summary["aggregate_methods"]["linear_ridge"]["pooled_flip_rate"])
        if qwen_summary.get("best_mlp_method") is not None:
            qwen_row["mlp_ceiling_rate"] = float(
                qwen_summary["aggregate_methods"][qwen_summary["best_mlp_method"]]["pooled_flip_rate"]
            )

    rows = [
        {
            "model": args.model_config_4b,
            "layer": int(args.target_layer_4b),
            "low_rank_linear_predictor": four_b_low_rank_predictor,
            "linear_ceiling_rate": four_b_linear,
            "linear_best_rank": int(c31_summary["best_rank"]),
            "linear_ridge_rate": four_b_linear_ridge,
            "mlp_ceiling_rate": four_b_mlp_rate,
            "mlp_method": four_b_mlp_method,
            "whole_residual_rate": four_b_whole,
            "linear_explains": (four_b_linear / four_b_whole) if four_b_whole > 0 else None,
            "nonlinear_explains": (four_b_mlp_rate / four_b_whole) if four_b_whole > 0 and four_b_mlp_rate is not None else None,
        },
        {
            "model": references["gemma3_12b_it"]["model"],
            "layer": references["gemma3_12b_it"]["layer"],
            "low_rank_linear_predictor": references["gemma3_12b_it"]["low_rank_linear_rate"],
            "linear_ceiling_rate": references["gemma3_12b_it"]["linear_ceiling_rate"],
            "linear_best_rank": references["gemma3_12b_it"]["linear_best_rank"],
            "linear_ridge_rate": None,
            "mlp_ceiling_rate": references["gemma3_12b_it"]["mlp_ceiling_rate"],
            "mlp_method": None,
            "whole_residual_rate": references["gemma3_12b_it"]["whole_residual_rate"],
            "linear_explains": references["gemma3_12b_it"]["linear_ceiling_rate"] / references["gemma3_12b_it"]["whole_residual_rate"],
            "nonlinear_explains": None,
        },
        {
            "model": qwen_row["model"],
            "layer": qwen_row["layer"],
            "low_rank_linear_predictor": qwen_low_rank,
            "linear_ceiling_rate": qwen_row["linear_ceiling_rate"],
            "linear_best_rank": qwen_row["linear_best_rank"],
            "linear_ridge_rate": qwen_linear_ridge,
            "mlp_ceiling_rate": qwen_row["mlp_ceiling_rate"],
            "mlp_method": qwen_summary.get("best_mlp_method") if qwen_summary else None,
            "whole_residual_rate": qwen_row["whole_residual_rate"],
            "linear_explains": (qwen_row["linear_ceiling_rate"] / qwen_row["whole_residual_rate"]) if qwen_row["whole_residual_rate"] > 0 else None,
            "nonlinear_explains": (qwen_row["mlp_ceiling_rate"] / qwen_row["whole_residual_rate"]) if qwen_row["mlp_ceiling_rate"] is not None and qwen_row["whole_residual_rate"] > 0 else None,
        },
    ]

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "paper_table.csv", index=False)

    markdown_lines = [
        "| model | layer | low-rank predictor | linear ceiling (best rank) | full linear ridge | MLP ceiling | whole residual | linear explains | nonlinear explains |",
        "| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        linear_label = f"{_format_rate(row['linear_ceiling_rate'])} (r={row['linear_best_rank']})"
        mlp_label = _format_rate(row["mlp_ceiling_rate"])
        if row.get("mlp_method"):
            mlp_label = f"{mlp_label} ({row['mlp_method']})"
        markdown_lines.append(
            "| {model} | {layer} | {low_rank} | {linear_label} | {linear_ridge} | {mlp_label} | {whole} | {linear_explains} | {nonlinear_explains} |".format(
                model=row["model"],
                layer=row["layer"],
                low_rank=_format_rate(row["low_rank_linear_predictor"]),
                linear_label=linear_label,
                linear_ridge=_format_rate(row["linear_ridge_rate"]),
                mlp_label=mlp_label,
                whole=_format_rate(row["whole_residual_rate"]),
                linear_explains=_format_rate(row["linear_explains"]),
                nonlinear_explains=_format_rate(row["nonlinear_explains"]),
            )
        )

    markdown_path = output_dir / "paper_table.md"
    markdown_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    summary = {
        "rows": rows,
        "csv_path": str(output_dir / "paper_table.csv"),
        "markdown_path": str(markdown_path),
    }
    _save_json(output_dir / "paper_table_summary.json", summary)
    return summary


def _plot_method_complexity(
    *,
    paper_table: dict[str, Any],
    output_dir: Path,
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = paper_table["rows"]
    complexity_order = [
        "low_rank_linear_predictor",
        "linear_ceiling_rate",
        "linear_ridge_rate",
        "mlp_ceiling_rate",
        "whole_residual_rate",
    ]
    complexity_labels = [
        "Low-rank linear",
        "Best linear ceiling",
        "Full linear ridge",
        "MLP ceiling",
        "Whole residual",
    ]
    colors = {
        "gemma3_4b_it": "#0B6E4F",
        "gemma3_12b_it": "#C44536",
        "qwen25_3b_instruct": "#33658A",
    }

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    x_positions = np.arange(len(complexity_order))
    for row in rows:
        y_values = [row.get(key) if row.get(key) is not None else np.nan for key in complexity_order]
        ax.plot(
            x_positions,
            y_values,
            marker="o",
            linewidth=2.0,
            markersize=6,
            label=f"{row['model']} L{row['layer']}",
            color=colors.get(row["model"], "#444444"),
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(complexity_labels, rotation=20)
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Intervention effectiveness by method complexity")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    plt.tight_layout()
    figure_path = output_dir / "method_complexity_figure.png"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(figure_path)


def main() -> None:
    configure_hf_environment()
    args = parse_args()
    _apply_smoke_overrides(args)

    seeds = _parse_int_list(args.seeds)
    requested_ranks = sorted(dict.fromkeys(rank for rank in _parse_int_list(args.rank_grid) if rank > 0))
    mlp_hidden_dims = sorted(dict.fromkeys(hidden for hidden in _parse_int_list(args.mlp_hidden_dims) if hidden > 0))
    output_dir = _prepare_output_dir(args)
    references = _load_reference_rows(args)
    _save_json(output_dir / "args.json", {**vars(args), "resolved_seeds": seeds, "resolved_rank_grid": requested_ranks, "resolved_mlp_hidden_dims": mlp_hidden_dims})

    seed_contexts: dict[int, dict[str, Any]] = {}
    c31_seed_results: dict[int, dict[str, Any]] = {}

    model_4b, tokenizer_4b, model_4b_config = load_model_from_config(args.model_config_4b)
    try:
        for split_seed in seeds:
            train_pool_data, test_data, split_meta = _build_master_split(
                task_version=args.task_version,
                split_seed=split_seed,
                train_pool_samples=args.train_pool_samples,
                predictor_train_samples=args.predictor_train_samples,
                val_samples=args.val_samples,
                test_samples=args.test_samples,
                prompt_variant=args.prompt_variant,
                template_variant=args.template_variant,
            )
            seed_dir = output_dir / "c3_1_rank_sweep" / f"seed_{split_seed}"
            seed_context = _prepare_seed_context(
                model_4b,
                tokenizer_4b,
                split_seed=split_seed,
                train_pool_data=train_pool_data,
                test_data=test_data,
                split_meta=split_meta,
                target_layer=args.target_layer_4b,
                batch_size=args.batch_size_4b,
                predictor_train_samples=args.predictor_train_samples,
                val_samples=args.val_samples,
                output_dir=seed_dir,
            )
            seed_contexts[split_seed] = seed_context
            c31_seed_results[split_seed] = _run_c31_seed(
                model_4b,
                tokenizer_4b,
                seed_context,
                requested_ranks=requested_ranks,
                output_dir=seed_dir,
                tost_margin=args.tost_margin,
            )
    finally:
        _release_model(model_4b, tokenizer_4b)

    c31_summary = _aggregate_c31(
        c31_seed_results,
        output_dir=output_dir / "c3_1_rank_sweep" / "aggregate",
        n_boot=args.bootstrap_samples,
        tost_margin=args.tost_margin,
    )

    c32_summary = None
    c32_seed_summaries: dict[int, dict[str, Any]] = {}
    whole_seed_metrics = {split_seed: context["whole_residual"] for split_seed, context in seed_contexts.items()}
    if c31_summary["should_run_c32"]:
        model_4b, tokenizer_4b, _ = load_model_from_config(args.model_config_4b)
        try:
            initial_specs = [
                {"name": "pca_rank2", "kind": "pca_rank2"},
                {"name": "linear_ridge", "kind": "linear_ridge"},
                {"name": "mlp_hidden_16", "kind": "mlp", "hidden_dim": 16},
            ]
            for split_seed in seeds:
                method_dir = output_dir / "c3_2_predictors" / f"seed_{split_seed}" / "stage1"
                c32_seed_summaries[split_seed] = _run_predictive_methods_seed(
                    model_4b,
                    tokenizer_4b,
                    seed_contexts[split_seed],
                    method_specs=initial_specs,
                    batch_size=args.batch_size_4b,
                    alpha=args.ridge_alpha,
                    mlp_epochs=args.mlp_epochs,
                    mlp_batch_size=args.mlp_batch_size,
                    mlp_lr=args.mlp_lr,
                    mlp_patience=args.mlp_patience,
                    output_dir=method_dir,
                )
        finally:
            _release_model(model_4b, tokenizer_4b)

        stage1_summary = _aggregate_method_family(
            c32_seed_summaries,
            method_names=["pca_rank2", "linear_ridge", "mlp_hidden_16"],
            whole_seed_metrics=whole_seed_metrics,
            n_boot=args.bootstrap_samples,
            tost_margin=args.tost_margin,
            output_dir=output_dir / "c3_2_predictors" / "aggregate_stage1",
        )

        if stage1_summary["should_run_extended_mlp"] and any(hidden in {64, 256} for hidden in mlp_hidden_dims):
            model_4b, tokenizer_4b, _ = load_model_from_config(args.model_config_4b)
            try:
                extended_specs = []
                if 64 in mlp_hidden_dims:
                    extended_specs.append({"name": "mlp_hidden_64", "kind": "mlp", "hidden_dim": 64})
                if 256 in mlp_hidden_dims:
                    extended_specs.append({"name": "mlp_hidden_256", "kind": "mlp", "hidden_dim": 256})
                for split_seed in seeds:
                    extended_dir = output_dir / "c3_2_predictors" / f"seed_{split_seed}" / "stage2"
                    extended_summary = _run_predictive_methods_seed(
                        model_4b,
                        tokenizer_4b,
                        seed_contexts[split_seed],
                        method_specs=extended_specs,
                        batch_size=args.batch_size_4b,
                        alpha=args.ridge_alpha,
                        mlp_epochs=args.mlp_epochs,
                        mlp_batch_size=args.mlp_batch_size,
                        mlp_lr=args.mlp_lr,
                        mlp_patience=args.mlp_patience,
                        output_dir=extended_dir,
                    )
                    c32_seed_summaries[split_seed]["methods"].update(extended_summary["methods"])
                    c32_seed_summaries[split_seed]["training_summaries"].update(extended_summary["training_summaries"])
                    _save_json(output_dir / "c3_2_predictors" / f"seed_{split_seed}" / "summary.json", c32_seed_summaries[split_seed])
            finally:
                _release_model(model_4b, tokenizer_4b)

        full_method_names = ["pca_rank2", "linear_ridge", "mlp_hidden_16"]
        if any("mlp_hidden_64" in summary["methods"] for summary in c32_seed_summaries.values()):
            full_method_names.append("mlp_hidden_64")
        if any("mlp_hidden_256" in summary["methods"] for summary in c32_seed_summaries.values()):
            full_method_names.append("mlp_hidden_256")
        c32_summary = _aggregate_method_family(
            c32_seed_summaries,
            method_names=full_method_names,
            whole_seed_metrics=whole_seed_metrics,
            n_boot=args.bootstrap_samples,
            tost_margin=args.tost_margin,
            output_dir=output_dir / "c3_2_predictors" / "aggregate_full",
        )
        c32_summary["stage1_summary_path"] = str(output_dir / "c3_2_predictors" / "aggregate_stage1" / "summary.json")
        _save_json(output_dir / "c3_2_predictors" / "summary.json", c32_summary)

    qwen_summary = None
    if c32_summary and c32_summary["trigger_qwen_followup"]:
        qwen_seed_summaries: dict[int, dict[str, Any]] = {}
        qwen_seed_contexts: dict[int, dict[str, Any]] = {}
        model_qwen, tokenizer_qwen, model_qwen_config = load_model_from_config(args.model_config_qwen)
        try:
            for split_seed in seeds:
                seed_dir = output_dir / "c3_3_qwen_followup" / f"seed_{split_seed}"
                qwen_seed_contexts[split_seed] = _prepare_seed_context(
                    model_qwen,
                    tokenizer_qwen,
                    split_seed=split_seed,
                    train_pool_data=seed_contexts[split_seed]["train_pool_data"],
                    test_data=seed_contexts[split_seed]["test_data"],
                    split_meta=seed_contexts[split_seed]["split_meta"],
                    target_layer=args.target_layer_qwen,
                    batch_size=args.batch_size_qwen,
                    predictor_train_samples=args.predictor_train_samples,
                    val_samples=args.val_samples,
                    output_dir=seed_dir,
                )
                qwen_specs = [
                    {"name": "linear_ridge", "kind": "linear_ridge"},
                    {"name": "mlp_hidden_16", "kind": "mlp", "hidden_dim": 16},
                    {"name": "mlp_hidden_64", "kind": "mlp", "hidden_dim": 64},
                ]
                qwen_seed_summaries[split_seed] = _run_predictive_methods_seed(
                    model_qwen,
                    tokenizer_qwen,
                    qwen_seed_contexts[split_seed],
                    method_specs=qwen_specs,
                    batch_size=args.batch_size_qwen,
                    alpha=args.ridge_alpha,
                    mlp_epochs=args.mlp_epochs,
                    mlp_batch_size=args.mlp_batch_size,
                    mlp_lr=args.mlp_lr,
                    mlp_patience=args.mlp_patience,
                    output_dir=seed_dir / "methods",
                )
        finally:
            _release_model(model_qwen, tokenizer_qwen)

        qwen_whole_seed_metrics = {split_seed: context["whole_residual"] for split_seed, context in qwen_seed_contexts.items()}
        qwen_summary = _aggregate_method_family(
            qwen_seed_summaries,
            method_names=["linear_ridge", "mlp_hidden_16", "mlp_hidden_64"],
            whole_seed_metrics=qwen_whole_seed_metrics,
            n_boot=args.bootstrap_samples,
            tost_margin=args.tost_margin,
            output_dir=output_dir / "c3_3_qwen_followup" / "aggregate",
        )
        qwen_summary["whole_residual"] = _aggregate_seed_metrics(qwen_whole_seed_metrics, n_boot=args.bootstrap_samples, seed=320)
        _save_json(output_dir / "c3_3_qwen_followup" / "summary.json", qwen_summary)

    paper_table = _build_paper_table(
        args=args,
        c31_summary=c31_summary,
        c32_summary=c32_summary,
        qwen_summary=qwen_summary,
        references=references,
        output_dir=output_dir / "paper_artifacts",
    )
    complexity_figure_path = _plot_method_complexity(paper_table=paper_table, output_dir=output_dir / "paper_artifacts")

    final_summary = {
        "experiment": "direction3_linear_ceiling",
        "description": "Direction 3 formal bundle for oracle linear ceiling, predictive nonlinear tests, and conditional Qwen follow-up",
        "config": {
            **vars(args),
            "resolved_seeds": seeds,
            "resolved_rank_grid": requested_ranks,
            "resolved_mlp_hidden_dims": mlp_hidden_dims,
            "git_commit": _get_git_commit(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_4b_config_path": model_4b_config.get("config_path"),
        },
        "references": references,
        "c3_1": c31_summary,
        "c3_2": c32_summary,
        "c3_3": qwen_summary,
        "paper_table": paper_table,
        "complexity_figure_path": complexity_figure_path,
    }
    if qwen_summary is None and c32_summary is not None:
        final_summary["c3_3_skip_reason"] = "4B MLP-16/64 did not significantly exceed linear ridge"
    if c32_summary is None:
        final_summary["c3_2_skip_reason"] = "C3-1 oracle linear sweep did not retain a significant gap to whole residual"

    _save_json(output_dir / "summary.json", final_summary)
    print(json.dumps({
        "output_dir": str(output_dir),
        "c3_1_adjudication": c31_summary["adjudication"],
        "c3_1_best_rank": c31_summary["best_rank"],
        "c3_2_ran": c32_summary is not None,
        "c3_3_ran": qwen_summary is not None,
        "paper_table_csv": paper_table["csv_path"],
        "complexity_figure": complexity_figure_path,
    }, indent=2))


if __name__ == "__main__":
    main()
