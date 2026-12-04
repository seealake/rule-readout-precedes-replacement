"""Stage B.2 runner: Qwen/Mistral mechanism deep-dive with 4B reference row.

This runner combines fresh fixed-layer measurements for Qwen2.5-3B and
Mistral-7B with archived Gemma 4B reference results. It covers:
  - intrinsic dimension at the target layer via TwoNN + spectral diagnostics
  - dense fixed-layer linear rank sweeps against the whole-residual ceiling
  - writer concentration from per-head necessity at the target attention layer
  - non-linear local-autoencoder interventions on Qwen
  - optional Qwen interface-invariance mini-sweep via the existing runner
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting.intrinsic_dim import (  # noqa: E402
    _bootstrap_twonn_intrinsic_dim,
    _estimate_twonn_intrinsic_dim,
)
from scripts.experiment_runner_utils import (  # noqa: E402
    add_wilson,
    aggregate_seed_metrics,
    compute_saturation_rank,
    get_git_commit,
    parse_int_list,
    prepare_output_dir,
    save_json,
)
from src.datasets.ruleswitch.generator import (  # noqa: E402
    estimate_unique_support_size,
    generate_disjoint_random_train_test,
)
from src.interventions.experiment_utils import (  # noqa: E402
    LOCAL_AE_SPECS,
    build_local_autoencoder,
    cache_sequence_activations,
    collect_paired_token_activations,
    collect_per_head_output_deltas,
    compute_gold_token_ids,
    compute_pca_basis,
    compute_projection_r2,
    compute_reconstruction_cosine,
    generate_baseline_outputs,
    reconstruct_differences,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
    run_per_head_zero_ablation,
    train_autoencoder,
)
from src.models.model_configs import load_model_from_config  # noqa: E402
from src.reporting.statistics import bootstrap_confidence_interval  # noqa: E402
from src.runtime import configure_hf_environment  # noqa: E402


configure_hf_environment()


DEFAULT_OUTPUT_ROOT = "runs/qwen_mechanism"
DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_REFERENCE_4B_DIRECTION3 = "results/direction3_linear_ceiling/20260412_093331/summary.json"
DEFAULT_REFERENCE_4B_PHASE6 = "results/phase6_diagnostics/20260411_full_phase6/stepC1_intrinsic_dimension/summary.json"
DEFAULT_REFERENCE_4B_ABLATION_ROWS = "results/per_head_ablation/formal_run_resume/per_head_rows.csv"
DEFAULT_REFERENCE_4B_INTERCHANGE = "results/per_head_interchange/20260416_215900/summary.json"
DEFAULT_QWEN_TEST_DATASET = "results/cross_model/qwen25_3b_instruct/output/20260409_204613/test_dataset.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage B.2 Qwen/Mistral mechanism deep-dive")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--task-version", default="v2.2")
    parser.add_argument("--prompt-variant", default="output")
    parser.add_argument("--template-variant", default="t1_current")
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-pool-samples", type=int, default=1000)
    parser.add_argument("--predictor-train-samples", type=int, default=800)
    parser.add_argument("--val-samples", type=int, default=100)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--qwen-model-config", default="qwen25_3b_instruct")
    parser.add_argument("--qwen-target-layer", type=int, default=32)
    parser.add_argument("--qwen-writer-layer", type=int, default=31)
    parser.add_argument("--qwen-batch-size", type=int, default=4)
    parser.add_argument("--qwen-test-dataset", default=DEFAULT_QWEN_TEST_DATASET)
    parser.add_argument("--mistral-model-config", default="mistral_7b_instruct")
    parser.add_argument("--mistral-target-layer", type=int, default=23)
    parser.add_argument("--mistral-writer-layer", type=int, default=23)
    parser.add_argument("--mistral-batch-size", type=int, default=2)
    parser.add_argument("--rank-grid", default="1,2,4,6,8,12,16,32,64")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--skip-mistral", action="store_true")
    parser.add_argument("--skip-qwen-mini-sweep", action="store_true")
    parser.add_argument("--mini-sweep-seeds", default="42,123,777")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_pool_samples = 160
    args.predictor_train_samples = 100
    args.val_samples = 20
    args.test_samples = 20
    args.rank_grid = "1,2,4,8"
    args.bootstrap_samples = 500
    args.mini_sweep_seeds = "42"


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _load_dataset_samples(path: Path) -> list[dict[str, Any]]:
    payload = _load_json(path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return payload["samples"]
    raise ValueError(f"Unsupported dataset payload shape at {path}")


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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
                "Fixed-layer split is infeasible under the current support: "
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


def _split_predictor_train_val_indices(
    n_total: int,
    train_samples: int,
    val_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if train_samples + val_samples > n_total:
        raise ValueError(
            f"Invalid predictor split: train={train_samples}, val={val_samples}, total={n_total}"
        )
    rng = np.random.default_rng(seed + 17)
    indices = np.arange(n_total)
    rng.shuffle(indices)
    val_idx = np.sort(indices[:val_samples])
    train_idx = np.sort(indices[val_samples : val_samples + train_samples])
    return train_idx, val_idx


def _build_eval_context(model, tokenizer, dataset: list[dict[str, Any]], *, batch_size: int) -> dict[str, Any]:
    return {
        "baseline_outputs": generate_baseline_outputs(model, tokenizer, dataset, batch_size=batch_size),
        "gold_base_ids": compute_gold_token_ids(tokenizer, dataset, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, dataset, "cf_answer"),
    }


def _spectral_rank(cumulative: np.ndarray, threshold: float) -> int:
    if cumulative.size == 0:
        return 0
    return int(np.searchsorted(cumulative, threshold, side="left") + 1)


def _resolve_twonn_report_value(two_nn: dict[str, Any], two_nn_bootstrap: dict[str, Any] | None = None) -> tuple[float, str]:
    estimate = float(two_nn.get("estimate", 0.0) or 0.0)
    n_valid = int(two_nn.get("n_valid", 0) or 0)
    if n_valid > 0 and np.isfinite(estimate) and estimate > 0:
        return estimate, "direct"
    if two_nn_bootstrap is not None:
        bootstrap_mean = float(two_nn_bootstrap.get("mean", 0.0) or 0.0)
        if np.isfinite(bootstrap_mean) and bootstrap_mean > 0:
            return bootstrap_mean, "bootstrap_mean"
    bootstrap95 = two_nn.get("bootstrap95")
    if isinstance(bootstrap95, dict):
        bootstrap_mean = float(bootstrap95.get("mean", 0.0) or 0.0)
        if np.isfinite(bootstrap_mean) and bootstrap_mean > 0:
            return bootstrap_mean, "bootstrap95_mean"
    return estimate, "direct"


def _run_intrinsic_dimension(
    deltas: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    singular_values = np.linalg.svd(deltas, compute_uv=False)
    variance = singular_values**2
    total = float(np.sum(variance))
    explained = variance / total if total > 0 else np.zeros_like(variance)
    cumulative = np.cumsum(explained)
    twonn = _estimate_twonn_intrinsic_dim(deltas)
    twonn_boot = _bootstrap_twonn_intrinsic_dim(deltas, n_boot=bootstrap_samples, seed=seed)
    twonn_report, twonn_report_source = _resolve_twonn_report_value(twonn, twonn_boot)
    return {
        "n_samples": int(deltas.shape[0]),
        "mean_delta_norm": float(np.mean(np.linalg.norm(deltas, axis=1))),
        "pca_rank_90": _spectral_rank(cumulative, 0.90),
        "pca_rank_95": _spectral_rank(cumulative, 0.95),
        "participation_ratio": float((variance.sum() ** 2) / (np.square(variance).sum() + 1e-10)) if variance.size else 0.0,
        "spectral_effective_rank": float(np.exp(-(explained[explained > 0] * np.log(explained[explained > 0])).sum())) if explained.size else 0.0,
        "two_nn": twonn,
        "two_nn_bootstrap": twonn_boot,
        "two_nn_report_value": float(twonn_report),
        "two_nn_report_source": twonn_report_source,
    }


def _run_rank_sweep(
    model,
    tokenizer,
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
    test_data: list[dict[str, Any]],
    *,
    layer_idx: int,
    batch_size: int,
    rank_grid: list[int],
    eval_context: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], int | None, list[dict[str, Any]]]:
    test_deltas = (test_cf - test_base).astype(np.float32)
    source_sequences = cache_sequence_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        prompt_key="cf_prompt",
        desc=f"Cache cf sequences L{layer_idx}",
    )
    whole_metric = run_answer_onset_window_patching(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        source_sequences=source_sequences,
        source_prompt_key="cf_prompt",
        baseline_outputs=eval_context["baseline_outputs"],
        gold_base_ids=eval_context["gold_base_ids"],
        gold_cf_ids=eval_context["gold_cf_ids"],
        return_records=True,
    )
    pca_info = compute_pca_basis(train_base, train_cf, rank=max(rank_grid))
    available_ranks = [rank for rank in rank_grid if rank <= pca_info["Vt"].shape[0]]
    rank_metrics: dict[int, dict[str, Any]] = {}
    rank_rows: list[dict[str, Any]] = []
    for rank in available_ranks:
        basis = pca_info["Vt"][:rank]
        projected = ((test_deltas @ basis.T) @ basis).astype(np.float32)
        metric = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=projected,
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            return_records=True,
        )
        rank_metrics[int(rank)] = metric
        rank_rows.append(
            {
                "rank": int(rank),
                "flip_to_cf_rate": float(metric["flip_to_cf_rate"]),
                "cf_preferred_rate": float(metric["cf_preferred_rate"]),
                "mean_delta_logp": float(metric["mean_delta_logp"]),
            }
        )
    saturation_rank, adjacent = compute_saturation_rank(rank_metrics, available_ranks=available_ranks, tost_margin=0.05)
    return add_wilson(whole_metric), rank_metrics, saturation_rank, rank_rows + adjacent


def _run_head_concentration(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    batch_size: int,
    eval_context: dict[str, Any],
    whole_residual_rate: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    per_head_deltas, meta = collect_per_head_output_deltas(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        desc=f"Per-head deltas L{layer_idx}",
    )
    full_metric = run_per_head_zero_ablation(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        per_head_output_deltas=per_head_deltas,
        ablated_heads=[],
        baseline_outputs=eval_context["baseline_outputs"],
        gold_base_ids=eval_context["gold_base_ids"],
        gold_cf_ids=eval_context["gold_cf_ids"],
        return_records=True,
    )
    head_rows: list[dict[str, Any]] = []
    for head_idx in range(meta["num_heads"]):
        ablated = run_per_head_zero_ablation(
            model,
            tokenizer,
            dataset,
            layer_idx=layer_idx,
            per_head_output_deltas=per_head_deltas,
            ablated_heads=[head_idx],
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            return_records=False,
        )
        necessity = float(full_metric["flip_to_cf_rate"] - ablated["flip_to_cf_rate"])
        head_rows.append(
            {
                "head_idx": int(head_idx),
                "full_attn_flip": float(full_metric["flip_to_cf_rate"]),
                "ablated_flip": float(ablated["flip_to_cf_rate"]),
                "necessity": necessity,
                "share_of_full_attention": _clip_unit(float(necessity / full_metric["flip_to_cf_rate"])) if full_metric["flip_to_cf_rate"] > 0 else 0.0,
                "share_of_whole_residual": _clip_unit(float(necessity / whole_residual_rate)) if whole_residual_rate > 0 else 0.0,
            }
        )
    head_df = pd.DataFrame(head_rows).sort_values("necessity", ascending=False).reset_index(drop=True)
    top1 = float(head_df.iloc[:1]["necessity"].sum()) if not head_df.empty else 0.0
    top3 = float(head_df.iloc[:3]["necessity"].sum()) if not head_df.empty else 0.0
    top5 = float(head_df.iloc[:5]["necessity"].sum()) if not head_df.empty else 0.0
    summary = {
        "full_attention_metric": add_wilson(full_metric),
        "num_heads": int(meta["num_heads"]),
        "top_head_idx": int(head_df.iloc[0]["head_idx"]) if not head_df.empty else None,
        "top1_necessity": top1,
        "top3_necessity": top3,
        "top5_necessity": top5,
        "top1_share_of_whole_residual": _clip_unit(float(top1 / whole_residual_rate)) if whole_residual_rate > 0 else 0.0,
        "top3_share_of_whole_residual": _clip_unit(float(top3 / whole_residual_rate)) if whole_residual_rate > 0 else 0.0,
        "top5_share_of_whole_residual": _clip_unit(float(top5 / whole_residual_rate)) if whole_residual_rate > 0 else 0.0,
        "top1_share_of_full_attention": _clip_unit(float(top1 / full_metric["flip_to_cf_rate"])) if full_metric["flip_to_cf_rate"] > 0 else 0.0,
        "top3_share_of_full_attention": _clip_unit(float(top3 / full_metric["flip_to_cf_rate"])) if full_metric["flip_to_cf_rate"] > 0 else 0.0,
        "top5_share_of_full_attention": _clip_unit(float(top5 / full_metric["flip_to_cf_rate"])) if full_metric["flip_to_cf_rate"] > 0 else 0.0,
    }
    return summary, head_df


def _run_autoencoder_suite(
    model,
    tokenizer,
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
    test_data: list[dict[str, Any]],
    *,
    layer_idx: int,
    seed: int,
    predictor_train_samples: int,
    val_samples: int,
    eval_context: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    train_idx, val_idx = _split_predictor_train_val_indices(
        len(train_base),
        predictor_train_samples,
        val_samples,
        seed,
    )
    combined_train = np.concatenate([train_base[train_idx], train_cf[train_idx]], axis=0).astype(np.float32)
    combined_val = np.concatenate([train_base[val_idx], train_cf[val_idx]], axis=0).astype(np.float32)
    test_deltas = (test_cf - test_base).astype(np.float32)

    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for ae_name in LOCAL_AE_SPECS:
        autoencoder = build_local_autoencoder(ae_name, train_base.shape[1])
        autoencoder, val_loss = train_autoencoder(
            autoencoder,
            combined_train,
            combined_val,
            epochs=100,
            batch_size=256,
            l1_weight=float(LOCAL_AE_SPECS[ae_name]["l1_weight"]),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        recon_deltas = reconstruct_differences(autoencoder, test_base, test_cf, batch_size=256)
        metric = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=recon_deltas,
            baseline_outputs=eval_context["baseline_outputs"],
            gold_base_ids=eval_context["gold_base_ids"],
            gold_cf_ids=eval_context["gold_cf_ids"],
            return_records=True,
        )
        diag = {
            "validation_loss": float(val_loss),
            "projection_r2": compute_projection_r2(test_deltas, recon_deltas, compute_pca_basis(test_base, test_cf, rank=min(8, test_base.shape[1]))["Vt"][: min(8, test_base.shape[1])]),
            "reconstruction_cosine": compute_reconstruction_cosine(test_deltas, recon_deltas),
        }
        summary[ae_name] = {
            "metric": add_wilson(metric),
            "diagnostics": diag,
        }
        rows.append(
            {
                "autoencoder": ae_name,
                "flip_to_cf_rate": float(metric["flip_to_cf_rate"]),
                "cf_preferred_rate": float(metric["cf_preferred_rate"]),
                "validation_loss": float(val_loss),
                "projection_r2_mean": float(diag["projection_r2"]["r2_mean"]),
                "reconstruction_cosine": float(diag["reconstruction_cosine"]),
            }
        )
    return summary, pd.DataFrame(rows)


def _aggregate_scalar_with_bootstrap(values: list[float], *, n_boot: int, seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    summary = bootstrap_confidence_interval(array, n_boot=n_boot, seed=seed)
    return {"mean": float(summary["mean"]), "low": float(summary["low"]), "high": float(summary["high"])}


def _aggregate_rank_metrics(rank_seed_metrics: dict[int, dict[int, dict[str, Any]]], *, n_boot: int) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    available_ranks = sorted({rank for metrics in rank_seed_metrics.values() for rank in metrics})
    for rank in available_ranks:
        seed_metrics = {seed: metrics[rank] for seed, metrics in rank_seed_metrics.items() if rank in metrics}
        aggregate[f"rank_{rank}"] = aggregate_seed_metrics(seed_metrics, n_boot=n_boot, seed=20260418)
    return aggregate


def _taxonomy_label(row: dict[str, Any]) -> str:
    sat_rank = row.get("sat_rank")
    if row["top1_share_wr"] >= 0.7 and sat_rank is not None and sat_rank <= 2 and row["two_nn_mean"] <= 4.0:
        return "mean-vector-like"
    if row["top1_share_wr"] <= 0.25 and sat_rank is not None and sat_rank >= 16 and row["two_nn_mean"] >= 8.0:
        return "distributed"
    return "weak-distributed"


def _clip_unit(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def _run_model_suite(
    *,
    model_config_name: str,
    target_layer: int,
    batch_size: int,
    seeds: list[int],
    train_pool_samples: int,
    predictor_train_samples: int,
    val_samples: int,
    test_samples: int,
    task_version: str,
    prompt_variant: str,
    template_variant: str,
    rank_grid: list[int],
    bootstrap_samples: int,
    output_dir: Path,
    run_autoencoders: bool,
    fixed_test_dataset_path: str | None = None,
    writer_layer: int | None = None,
) -> dict[str, Any]:
    model, tokenizer, _ = load_model_from_config(model_config_name)
    try:
        per_seed_summary: dict[str, Any] = {}
        whole_seed_metrics: dict[int, dict[str, Any]] = {}
        rank_seed_metrics: dict[int, dict[int, dict[str, Any]]] = {}
        intrinsic_rows: list[dict[str, Any]] = []
        concentration_rows: list[dict[str, Any]] = []
        ae_rows_all: list[pd.DataFrame] = []
        ae_seed_best: list[float] = []
        saturation_per_seed: list[int] = []

        for seed in seeds:
            train_pool, test_data, split_meta = _build_master_split(
                task_version=task_version,
                split_seed=seed,
                train_pool_samples=train_pool_samples,
                predictor_train_samples=predictor_train_samples,
                val_samples=val_samples,
                test_samples=test_samples,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            if fixed_test_dataset_path:
                test_data = _load_dataset_samples(REPO_ROOT / fixed_test_dataset_path)
                if len(test_data) > test_samples:
                    test_data = test_data[:test_samples]
                split_meta["test_data_source"] = fixed_test_dataset_path
                split_meta["actual_test_samples"] = int(len(test_data))
            eval_context = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)
            train_base, train_cf = collect_paired_token_activations(
                model,
                tokenizer,
                train_pool,
                layer_idx=target_layer,
                hook_point="resid_post",
                desc_prefix=f"Seed {seed} train L{target_layer}",
            )
            test_base, test_cf = collect_paired_token_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=target_layer,
                hook_point="resid_post",
                desc_prefix=f"Seed {seed} test L{target_layer}",
            )
            intrinsic = _run_intrinsic_dimension(train_cf - train_base, bootstrap_samples=bootstrap_samples, seed=seed)
            whole_metric, rank_metrics, saturation_rank, rank_rows = _run_rank_sweep(
                model,
                tokenizer,
                train_base,
                train_cf,
                test_base,
                test_cf,
                test_data,
                layer_idx=target_layer,
                batch_size=batch_size,
                rank_grid=rank_grid,
                eval_context=eval_context,
            )
            concentration, concentration_df = _run_head_concentration(
                model,
                tokenizer,
                test_data,
                layer_idx=int(writer_layer if writer_layer is not None else target_layer),
                batch_size=batch_size,
                eval_context=eval_context,
                whole_residual_rate=float(whole_metric["flip_to_cf_rate"]),
            )
            ae_summary = None
            ae_df = None
            if run_autoencoders:
                ae_summary, ae_df = _run_autoencoder_suite(
                    model,
                    tokenizer,
                    train_base,
                    train_cf,
                    test_base,
                    test_cf,
                    test_data,
                    layer_idx=target_layer,
                    seed=seed,
                    predictor_train_samples=predictor_train_samples,
                    val_samples=val_samples,
                    eval_context=eval_context,
                )
                best_flip = max(float(item["metric"]["flip_to_cf_rate"]) for item in ae_summary.values())
                ae_seed_best.append(best_flip)
                ae_df.insert(0, "seed", seed)
                ae_rows_all.append(ae_df)

            whole_seed_metrics[seed] = whole_metric
            rank_seed_metrics[seed] = rank_metrics
            intrinsic_rows.append(
                {
                    "seed": int(seed),
                    "two_nn_mean": float(intrinsic["two_nn_report_value"]),
                    "two_nn_boot_low": float(intrinsic["two_nn_bootstrap"]["low"]),
                    "two_nn_boot_high": float(intrinsic["two_nn_bootstrap"]["high"]),
                    "participation_ratio": float(intrinsic["participation_ratio"]),
                    "pca_rank_90": int(intrinsic["pca_rank_90"]),
                    "pca_rank_95": int(intrinsic["pca_rank_95"]),
                }
            )
            concentration_rows.append(
                {
                    "seed": int(seed),
                    "top_head_idx": concentration["top_head_idx"],
                    "top1_share_wr": float(concentration["top1_share_of_whole_residual"]),
                    "top3_share_wr": float(concentration["top3_share_of_whole_residual"]),
                    "top5_share_wr": float(concentration["top5_share_of_whole_residual"]),
                }
            )
            if saturation_rank is not None:
                saturation_per_seed.append(int(saturation_rank))

            per_seed_summary[str(seed)] = {
                "split_meta": split_meta,
                "intrinsic_dimension": intrinsic,
                "whole_residual": whole_metric,
                "rank_rows": rank_rows,
                "head_concentration": concentration,
                "head_rows": concentration_df.to_dict(orient="records"),
                "autoencoders": ae_summary,
            }

        intrinsic_df = pd.DataFrame(intrinsic_rows)
        concentration_df = pd.DataFrame(concentration_rows)
        aggregate_ranks = _aggregate_rank_metrics(rank_seed_metrics, n_boot=bootstrap_samples)
        whole_aggregate = aggregate_seed_metrics(whole_seed_metrics, n_boot=bootstrap_samples, seed=20260418)
        ae_best_summary = _aggregate_scalar_with_bootstrap(ae_seed_best, n_boot=bootstrap_samples, seed=20260418) if ae_seed_best else None
        saturation_mode = Counter(saturation_per_seed).most_common(1)[0][0] if saturation_per_seed else None

        result = {
            "model_config": model_config_name,
            "target_layer": int(target_layer),
            "seeds": [int(seed) for seed in seeds],
            "whole_residual": whole_aggregate,
            "aggregate_rank_metrics": aggregate_ranks,
            "intrinsic_dimension": {
                "two_nn": _aggregate_scalar_with_bootstrap(intrinsic_df["two_nn_mean"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "participation_ratio": _aggregate_scalar_with_bootstrap(intrinsic_df["participation_ratio"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "pca_rank_90": _aggregate_scalar_with_bootstrap(intrinsic_df["pca_rank_90"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "pca_rank_95": _aggregate_scalar_with_bootstrap(intrinsic_df["pca_rank_95"].tolist(), n_boot=bootstrap_samples, seed=20260418),
            },
            "head_concentration": {
                "top1_share_wr": _aggregate_scalar_with_bootstrap(concentration_df["top1_share_wr"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "top3_share_wr": _aggregate_scalar_with_bootstrap(concentration_df["top3_share_wr"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "top5_share_wr": _aggregate_scalar_with_bootstrap(concentration_df["top5_share_wr"].tolist(), n_boot=bootstrap_samples, seed=20260418),
                "mode_top_head_idx": Counter(concentration_df["top_head_idx"].dropna().astype(int).tolist()).most_common(1)[0][0] if not concentration_df.empty else None,
            },
            "autoencoder_best_flip": ae_best_summary,
            "saturation_rank_mode": int(saturation_mode) if saturation_mode is not None else None,
            "per_seed": per_seed_summary,
        }

        intrinsic_df.to_csv(output_dir / f"{model_config_name}_intrinsic_rows.csv", index=False)
        concentration_df.to_csv(output_dir / f"{model_config_name}_concentration_rows.csv", index=False)
        if ae_rows_all:
            pd.concat(ae_rows_all, ignore_index=True).to_csv(output_dir / f"{model_config_name}_autoencoder_rows.csv", index=False)
        return result
    finally:
        _release_model(model, tokenizer)


def _load_4b_reference() -> dict[str, Any]:
    direction3 = _load_json(REPO_ROOT / DEFAULT_REFERENCE_4B_DIRECTION3)
    phase6 = _load_json(REPO_ROOT / DEFAULT_REFERENCE_4B_PHASE6)
    ablation_rows = pd.read_csv(REPO_ROOT / DEFAULT_REFERENCE_4B_ABLATION_ROWS)
    interchange = _load_json(REPO_ROOT / DEFAULT_REFERENCE_4B_INTERCHANGE)

    l23_rows = ablation_rows[ablation_rows["layer"] == 23].copy()
    mean_per_head = l23_rows.groupby("head", as_index=False)["necessity_score"].mean().sort_values("necessity_score", ascending=False)
    direction3_c31 = direction3.get("c3_1", direction3)
    whole_rate = float(direction3_c31["aggregate_rank_metrics"]["rank_2"]["pooled_flip_rate"])
    full_wr = float(direction3_c31["whole_residual"]["pooled_flip_rate"])
    intrinsic = phase6["models"]["gemma3_4b_it"]
    top1 = float(mean_per_head.iloc[:1]["necessity_score"].sum())
    top3 = float(mean_per_head.iloc[:3]["necessity_score"].sum())
    top5 = float(mean_per_head.iloc[:5]["necessity_score"].sum())
    head_table = interchange["aggregate"]["layers"]["layer_23"]["head_table"]
    top_head_row = head_table[0]
    twonn_report, twonn_source = _resolve_twonn_report_value(intrinsic["two_nn"])
    return {
        "model_config": "gemma3_4b_it",
        "target_layer": 23,
        "whole_residual_rate": full_wr,
        "rank_2_rate": whole_rate,
        "saturation_rank_mode": 2,
        "intrinsic_dimension": {
            "two_nn": {
                "mean": float(twonn_report),
                "low": float(intrinsic["two_nn"]["bootstrap95"]["low"]),
                "high": float(intrinsic["two_nn"]["bootstrap95"]["high"]),
                "source": twonn_source,
            },
            "participation_ratio": float(intrinsic["pca_spectrum"]["participation_ratio"]),
            "pca_rank_90": int(np.searchsorted(np.asarray(intrinsic["pca_spectrum"]["cumulative_explained_variance_ratio"]), 0.90, side="left") + 1),
        },
        "head_concentration": {
            "top_head_idx": int(mean_per_head.iloc[0]["head"]),
            "top1_share_wr": _clip_unit(float(top1 / full_wr)),
            "top3_share_wr": _clip_unit(float(top3 / full_wr)),
            "top5_share_wr": _clip_unit(float(top5 / full_wr)),
        },
        "top_head_sufficiency": float(top_head_row["mean_sufficiency"]),
    }


def _run_qwen_mini_sweep(args: argparse.Namespace, output_dir: Path) -> dict[str, Any] | None:
    if args.skip_qwen_mini_sweep:
        return None
    mini_dir = output_dir / "qwen_interface_mini_sweep"
    mini_sweep_train_pool = min(
        args.train_pool_samples,
        estimate_unique_support_size("v2.2") - args.test_samples,
    )
    if mini_sweep_train_pool <= 0:
        raise ValueError(
            "Qwen interface mini-sweep is infeasible under the current split settings: "
            f"test_samples={args.test_samples} exhausts the available v2.2 support"
        )
    if mini_sweep_train_pool < args.train_pool_samples:
        print(
            "[qwen_mini_sweep] reducing train_pool from "
            f"{args.train_pool_samples} to {mini_sweep_train_pool} to preserve disjoint train/test sampling"
        )
    command = [
        sys.executable,
        str(SCRIPT_DIR / "run_interface_invariance.py"),
        "--models",
        "qwen25_3b_instruct",
        "--variants",
        "output,switch_natural,blank_line,multi_switch",
        "--seed-list",
        args.mini_sweep_seeds,
        "--train-pool",
        str(mini_sweep_train_pool),
        "--test-samples",
        str(args.test_samples),
        "--batch-size",
        str(args.qwen_batch_size),
        "--output-dir",
        str(mini_dir),
    ]
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    summary = _load_json(mini_dir / "summary.json")
    compact = pd.read_csv(mini_dir / "compact_summary.csv")
    qwen_rows = compact[compact["model"] == "qwen25_3b_instruct"].copy()
    return {
        "summary": summary,
        "rows": qwen_rows.to_dict(orient="records"),
        "output_dir": str(mini_dir),
    }


def _plot_comparison(comparison_df: pd.DataFrame, output_dir: Path) -> None:
    colors = ["#1f4e79", "#d95f02", "#7570b3"][: len(comparison_df)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    axes[0].bar(comparison_df["model"], comparison_df["whole_residual_flip"], color=colors)
    axes[0].set_title("Whole residual")
    axes[0].set_ylim(0.0, 1.0)
    axes[1].bar(comparison_df["model"], comparison_df["two_nn_mean"], color=colors)
    axes[1].set_title("TwoNN intrinsic dim")
    axes[2].bar(comparison_df["model"], comparison_df["top1_share_wr"], color=colors)
    axes[2].set_title("Top-1 writer share")
    axes[2].set_ylim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(output_dir / "mechanism_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    if args.skip_qwen and args.skip_mistral:
        raise ValueError("At least one of Qwen or Mistral must remain enabled")
    output_dir = prepare_output_dir(output_root=args.output_root, output_dir=args.output_dir)
    seeds = parse_int_list(args.seed_list)
    rank_grid = parse_int_list(args.rank_grid)

    qwen_suite = None
    if not args.skip_qwen:
        qwen_suite = _run_model_suite(
            model_config_name=args.qwen_model_config,
            target_layer=args.qwen_target_layer,
            batch_size=args.qwen_batch_size,
            seeds=seeds,
            train_pool_samples=args.train_pool_samples,
            predictor_train_samples=args.predictor_train_samples,
            val_samples=args.val_samples,
            test_samples=args.test_samples,
            task_version=args.task_version,
            prompt_variant=args.prompt_variant,
            template_variant=args.template_variant,
            rank_grid=rank_grid,
            bootstrap_samples=args.bootstrap_samples,
            output_dir=output_dir,
            run_autoencoders=True,
            fixed_test_dataset_path=args.qwen_test_dataset,
            writer_layer=args.qwen_writer_layer,
        )
    mistral_suite = None
    if not args.skip_mistral:
        mistral_suite = _run_model_suite(
            model_config_name=args.mistral_model_config,
            target_layer=args.mistral_target_layer,
            batch_size=args.mistral_batch_size,
            seeds=seeds,
            train_pool_samples=args.train_pool_samples,
            predictor_train_samples=args.predictor_train_samples,
            val_samples=args.val_samples,
            test_samples=args.test_samples,
            task_version=args.task_version,
            prompt_variant=args.prompt_variant,
            template_variant=args.template_variant,
            rank_grid=rank_grid,
            bootstrap_samples=args.bootstrap_samples,
            output_dir=output_dir,
            run_autoencoders=False,
            fixed_test_dataset_path=None,
            writer_layer=args.mistral_writer_layer,
        )
    reference_4b = _load_4b_reference()
    qwen_mini_sweep = _run_qwen_mini_sweep(args, output_dir) if not args.skip_qwen else None

    comparison_rows = [
        {
            "model": "gemma3_4b_it",
            "target_layer": 23,
            "whole_residual_flip": float(reference_4b["whole_residual_rate"]),
            "sat_rank": int(reference_4b["saturation_rank_mode"]),
            "two_nn_mean": float(reference_4b["intrinsic_dimension"]["two_nn"]["mean"]),
            "pca_rank_90": int(reference_4b["intrinsic_dimension"]["pca_rank_90"]),
            "top1_share_wr": float(reference_4b["head_concentration"]["top1_share_wr"]),
            "top3_share_wr": float(reference_4b["head_concentration"]["top3_share_wr"]),
            "top5_share_wr": float(reference_4b["head_concentration"]["top5_share_wr"]),
            "best_nonlinear_flip": None,
        },
    ]
    if qwen_suite is not None:
        comparison_rows.append(
            {
                "model": args.qwen_model_config,
                "target_layer": int(args.qwen_target_layer),
                "whole_residual_flip": float(qwen_suite["whole_residual"]["pooled_flip_rate"]),
                "sat_rank": int(qwen_suite["saturation_rank_mode"]) if qwen_suite["saturation_rank_mode"] is not None else None,
                "two_nn_mean": float(qwen_suite["intrinsic_dimension"]["two_nn"]["mean"]),
                "pca_rank_90": int(round(qwen_suite["intrinsic_dimension"]["pca_rank_90"]["mean"])),
                "top1_share_wr": float(qwen_suite["head_concentration"]["top1_share_wr"]["mean"]),
                "top3_share_wr": float(qwen_suite["head_concentration"]["top3_share_wr"]["mean"]),
                "top5_share_wr": float(qwen_suite["head_concentration"]["top5_share_wr"]["mean"]),
                "best_nonlinear_flip": float(qwen_suite["autoencoder_best_flip"]["mean"]) if qwen_suite["autoencoder_best_flip"] else None,
            }
        )
    if mistral_suite is not None:
        comparison_rows.append(
            {
                "model": args.mistral_model_config,
                "target_layer": int(args.mistral_target_layer),
                "whole_residual_flip": float(mistral_suite["whole_residual"]["pooled_flip_rate"]),
                "sat_rank": int(mistral_suite["saturation_rank_mode"]) if mistral_suite["saturation_rank_mode"] is not None else None,
                "two_nn_mean": float(mistral_suite["intrinsic_dimension"]["two_nn"]["mean"]),
                "pca_rank_90": int(round(mistral_suite["intrinsic_dimension"]["pca_rank_90"]["mean"])),
                "top1_share_wr": float(mistral_suite["head_concentration"]["top1_share_wr"]["mean"]),
                "top3_share_wr": float(mistral_suite["head_concentration"]["top3_share_wr"]["mean"]),
                "top5_share_wr": float(mistral_suite["head_concentration"]["top5_share_wr"]["mean"]),
                "best_nonlinear_flip": None,
            }
        )
    for row in comparison_rows:
        row["taxonomy_family"] = _taxonomy_label(row)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(output_dir / "mechanism_comparison.csv", index=False)
    _plot_comparison(comparison_df, output_dir)

    summary = {
        "script": Path(__file__).name,
        "git_commit": get_git_commit(REPO_ROOT),
        "config": {
            "seeds": [int(seed) for seed in seeds],
            "rank_grid": rank_grid,
            "task_version": args.task_version,
            "prompt_variant": args.prompt_variant,
            "template_variant": args.template_variant,
        },
        "reference_4b": reference_4b,
        "qwen_suite": qwen_suite,
        "mistral_suite": mistral_suite,
        "qwen_mini_sweep": qwen_mini_sweep,
        "comparison_rows": comparison_rows,
    }
    save_json(output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
