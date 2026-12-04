"""Formal runner for the Multi-Site Ceiling Test.

This experiment reuses the formal Direction 3 train/test splits and asks where the
4B linear-ceiling gap comes from:

- cross-layer joint coordination at the canonical late answer-onset site
- cross-token joint coordination inside the canonical answer-onset neighborhood

The runner is intentionally self-contained and writes per-seed plus aggregate
artifacts suitable for the paper log.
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

from src.datasets.ruleswitch.generator import compute_token_positions
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_window_patching,
    run_multi_site_delta_intervention,
)
from src.models.hf_wrapper import _get_hook_module, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, mcnemar_exact, paired_bootstrap_mean_difference, wilson_score_interval
from src.runtime import configure_hf_environment


DEFAULT_DIRECTION3_BUNDLE = "results/direction3_linear_ceiling/20260412_093331"
DEFAULT_OUTPUT_ROOT = "runs/multi_site_ceiling_test"
DEFAULT_LAYERS = [22, 23, 24]
DEFAULT_SEED_DIR = "c3_1_rank_sweep"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the formal multi-site ceiling test")
    parser.add_argument("--direction3-bundle", default=DEFAULT_DIRECTION3_BUNDLE)
    parser.add_argument("--direction3-seed-subdir", default=DEFAULT_SEED_DIR)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--layers", default=",".join(str(layer) for layer in DEFAULT_LAYERS))
    parser.add_argument("--target-layer", type=int, default=23)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--stop-loss-abs-gain", type=float, default=0.05)
    parser.add_argument("--seed-list", default=None, help="Optional comma-separated subset of Direction 3 seeds to run")
    return parser.parse_args()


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


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return ((true_diff @ basis.T) @ basis).astype(np.float32)


def _add_wilson(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    successes = int(sum(1 for record in metrics.get("sample_records", []) if record.get("is_valid", False) and record.get("flip_to_cf", False)))
    lower, upper = wilson_score_interval(successes, int(metrics.get("n_total", 0)))
    result["flip_count"] = successes
    result["wilson95_low"] = lower
    result["wilson95_high"] = upper
    return result


def _get_seed_dirs(bundle_dir: Path, subdir_name: str, seed_filter: set[int] | None = None) -> list[Path]:
    seed_root = bundle_dir / subdir_name
    seed_dirs = sorted(path for path in seed_root.glob("seed_*") if path.is_dir())
    if seed_filter is None:
        return seed_dirs
    return [path for path in seed_dirs if int(path.name.split("_")[-1]) in seed_filter]


def _make_site_spec(
    *,
    layer_idx: int,
    deltas: np.ndarray,
    position_mode: str,
    token_offsets: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "layer_idx": int(layer_idx),
        "hook_point": "resid_post",
        "deltas": deltas.astype(np.float32),
        "position_key": "answer_start",
        "position_mode": position_mode,
        "token_offsets": [] if token_offsets is None else list(token_offsets),
    }


def _flip_array(metrics: dict[str, Any]) -> np.ndarray:
    records = sorted(metrics.get("sample_records", []), key=lambda record: int(record["sample_index"]))
    return np.asarray(
        [1.0 if record.get("is_valid", False) and record.get("flip_to_cf", False) else 0.0 for record in records],
        dtype=np.float32,
    )


def _comparison_summary(reference: dict[str, Any], candidate: dict[str, Any], *, bootstrap_samples: int, seed: int) -> dict[str, Any]:
    ref = _flip_array(reference)
    cand = _flip_array(candidate)
    return {
        "delta_rate": float(cand.mean() - ref.mean()),
        "paired_bootstrap": paired_bootstrap_mean_difference(ref, cand, n_boot=bootstrap_samples, seed=seed),
        "mcnemar_exact": mcnemar_exact(ref, cand),
    }


def _pooled_metrics(metrics_by_seed: dict[int, dict[str, Any]], *, bootstrap_samples: int, seed_anchor: int) -> dict[str, Any]:
    per_seed = []
    pooled_arrays = []
    pooled_flip_count = 0
    pooled_total = 0
    for seed, metrics in sorted(metrics_by_seed.items()):
        rate = float(metrics["flip_to_cf_rate"])
        total = int(metrics["n_total"])
        flip_count = int(metrics["flip_count"])
        per_seed.append(
            {
                "seed": int(seed),
                "flip_to_cf_rate": rate,
                "flip_count": flip_count,
                "n_total": total,
                "n_valid": int(metrics["n_valid"]),
            }
        )
        pooled_arrays.append(_flip_array(metrics))
        pooled_flip_count += flip_count
        pooled_total += total

    pooled = np.concatenate(pooled_arrays, axis=0) if pooled_arrays else np.zeros(0, dtype=np.float32)
    low, high = wilson_score_interval(pooled_flip_count, pooled_total)
    seed_rates = np.asarray([row["flip_to_cf_rate"] for row in per_seed], dtype=np.float64)
    return {
        "pooled_flip_rate": float(pooled.mean()) if pooled.size else 0.0,
        "pooled_flip_count": int(pooled_flip_count),
        "pooled_n": int(pooled_total),
        "pooled_wilson95_low": float(low),
        "pooled_wilson95_high": float(high),
        "seed_mean_flip_rate": float(seed_rates.mean()) if seed_rates.size else 0.0,
        "seed_bootstrap95": bootstrap_confidence_interval(seed_rates, n_boot=bootstrap_samples, seed=seed_anchor),
        "per_seed": per_seed,
        "n_seeds": len(per_seed),
        "n_valid_total": int(pooled.size),
    }


def _aggregate_comparison(
    reference_by_seed: dict[int, dict[str, Any]],
    candidate_by_seed: dict[int, dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed_anchor: int,
) -> dict[str, Any]:
    ref_arrays = []
    cand_arrays = []
    for seed in sorted(reference_by_seed):
        ref_arrays.append(_flip_array(reference_by_seed[seed]))
        cand_arrays.append(_flip_array(candidate_by_seed[seed]))
    ref = np.concatenate(ref_arrays, axis=0)
    cand = np.concatenate(cand_arrays, axis=0)
    return {
        "delta_rate": float(cand.mean() - ref.mean()),
        "paired_bootstrap": paired_bootstrap_mean_difference(ref, cand, n_boot=bootstrap_samples, seed=seed_anchor),
        "mcnemar_exact": mcnemar_exact(ref, cand),
    }


def _render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _format_float(value: float | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _collect_multilayer_token_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_indices: list[int],
    prompt_key: str,
) -> dict[int, np.ndarray]:
    modules = {layer_idx: _get_hook_module(model, layer_idx, "resid_post") for layer_idx in layer_indices}
    outputs = {layer_idx: [] for layer_idx in layer_indices}

    for sample in dataset:
        prompt = sample[prompt_key]
        token_positions = compute_token_positions(prompt, tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            raise ValueError("Missing answer_start in dataset sample")

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer_idx, module in modules.items():
            def _make_hook(index: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[index] = hidden[0].detach().cpu().float()

                return _hook

            handles.append(module.register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for handle in handles:
                handle.remove()

        for layer_idx in layer_indices:
            hidden = captured[layer_idx]
            if answer_pos >= hidden.shape[0]:
                raise IndexError(f"Token position {answer_pos} out of range at L{layer_idx}")
            outputs[layer_idx].append(hidden[answer_pos].numpy())

    return {layer_idx: np.stack(values, axis=0).astype(np.float32) for layer_idx, values in outputs.items()}


def _collect_multilayer_paired_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_indices: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    base = _collect_multilayer_token_activations(model, tokenizer, dataset, layer_indices=layer_indices, prompt_key="prompt")
    cf = _collect_multilayer_token_activations(model, tokenizer, dataset, layer_indices=layer_indices, prompt_key="cf_prompt")
    return base, cf


def _decode_answer_window_tokens(tokenizer, prompt: str) -> list[dict[str, Any]]:
    token_positions = compute_token_positions(prompt, tokenizer)
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoding = tokenizer(chat_prompt)
    start = max(0, token_positions["answer_start"] - 2)
    end = min(len(encoding["input_ids"]) - 1, token_positions["generation_boundary"] + 1)
    rows = []
    for token_index in range(start, end + 1):
        rows.append(
            {
                "token_index": int(token_index),
                "token_text": tokenizer.decode([encoding["input_ids"][token_index]]),
            }
        )
    return rows


def _run_seed(
    model,
    tokenizer,
    *,
    seed_dir: Path,
    layer_indices: list[int],
    target_layer: int,
    batch_size: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    seed = int(seed_dir.name.split("_")[-1])
    seed_output_dir = seed_dir.parent.parent.parent / "_unused"
    del seed_output_dir

    train_pool = _load_json(seed_dir / "datasets" / "train_pool.json")
    test_data = _load_json(seed_dir / "datasets" / "test.json")

    baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
    gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
    gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

    train_base, train_cf = _collect_multilayer_paired_activations(model, tokenizer, train_pool, layer_indices=layer_indices)
    test_base, test_cf = _collect_multilayer_paired_activations(model, tokenizer, test_data, layer_indices=layer_indices)

    layer_payloads = {}
    for layer_idx in layer_indices:
        pca_info = compute_pca_basis(train_base[layer_idx], train_cf[layer_idx], rank=2)
        basis = pca_info["Vt"][:2].astype(np.float32)
        projected = _project_rank_delta((test_cf[layer_idx] - test_base[layer_idx]).astype(np.float32), basis)
        layer_payloads[layer_idx] = {
            "basis": basis,
            "explained_variance": [float(value) for value in pca_info["explained_variance"]],
            "projected_delta": projected,
        }

    whole_sources = cache_sequence_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        prompt_key="cf_prompt",
        desc=f"Multi-site whole cache seed {seed} L{target_layer}",
    )
    whole_residual = run_answer_onset_window_patching(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        source_sequences=whole_sources,
        source_prompt_key="cf_prompt",
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        return_records=True,
    )
    whole_residual = _add_wilson(whole_residual)
    del whole_sources
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    layer_conditions = {
        "single_window_l23": [
            _make_site_spec(layer_idx=target_layer, deltas=layer_payloads[target_layer]["projected_delta"], position_mode="through_end")
        ],
        "joint_window_l23_l24": [
            _make_site_spec(layer_idx=23, deltas=layer_payloads[23]["projected_delta"], position_mode="through_end"),
            _make_site_spec(layer_idx=24, deltas=layer_payloads[24]["projected_delta"], position_mode="through_end"),
        ],
        "joint_window_l22_l23_l24": [
            _make_site_spec(layer_idx=22, deltas=layer_payloads[22]["projected_delta"], position_mode="through_end"),
            _make_site_spec(layer_idx=23, deltas=layer_payloads[23]["projected_delta"], position_mode="through_end"),
            _make_site_spec(layer_idx=24, deltas=layer_payloads[24]["projected_delta"], position_mode="through_end"),
        ],
    }
    token_conditions = {
        "token_onset_only_l23": [
            _make_site_spec(layer_idx=target_layer, deltas=layer_payloads[target_layer]["projected_delta"], position_mode="offsets", token_offsets=[0])
        ],
        "token_onset_minus1_plus_onset_l23": [
            _make_site_spec(layer_idx=target_layer, deltas=layer_payloads[target_layer]["projected_delta"], position_mode="offsets", token_offsets=[-1, 0])
        ],
        "token_onset_plus_onsetplus1_l23": [
            _make_site_spec(layer_idx=target_layer, deltas=layer_payloads[target_layer]["projected_delta"], position_mode="offsets", token_offsets=[0, 1])
        ],
    }

    seed_results = {
        "seed": seed,
        "target_layer": target_layer,
        "layers": layer_indices,
        "whole_residual_l23_window": whole_residual,
        "layer_payloads": {
            str(layer_idx): {
                "explained_variance": payload["explained_variance"],
            }
            for layer_idx, payload in layer_payloads.items()
        },
        "token_neighborhood": {
            "positions": compute_token_positions(test_data[0]["prompt"], tokenizer),
            "decoded_window": _decode_answer_window_tokens(tokenizer, test_data[0]["prompt"]),
        },
        "layer_conditions": {},
        "token_conditions": {},
    }

    for condition_name, site_specs in layer_conditions.items():
        metrics = run_multi_site_delta_intervention(
            model,
            tokenizer,
            test_data,
            site_specs=site_specs,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
            return_records=True,
        )
        metrics = _add_wilson(metrics)
        seed_results["layer_conditions"][condition_name] = metrics

    for condition_name, site_specs in token_conditions.items():
        metrics = run_multi_site_delta_intervention(
            model,
            tokenizer,
            test_data,
            site_specs=site_specs,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
            return_records=True,
        )
        metrics = _add_wilson(metrics)
        seed_results["token_conditions"][condition_name] = metrics

    single_window = seed_results["layer_conditions"]["single_window_l23"]
    onset_only = seed_results["token_conditions"]["token_onset_only_l23"]
    for condition_name, metrics in seed_results["layer_conditions"].items():
        if condition_name == "single_window_l23":
            continue
        metrics["vs_single_window"] = _comparison_summary(single_window, metrics, bootstrap_samples=bootstrap_samples, seed=seed + 1)
    for condition_name, metrics in seed_results["token_conditions"].items():
        if condition_name != "token_onset_only_l23":
            metrics["vs_onset_only"] = _comparison_summary(onset_only, metrics, bootstrap_samples=bootstrap_samples, seed=seed + 11)
        metrics["vs_single_window"] = _comparison_summary(single_window, metrics, bootstrap_samples=bootstrap_samples, seed=seed + 21)

    return seed_results


def _plot_aggregate(frame: pd.DataFrame, *, single_window_rate: float, onset_only_rate: float, whole_rate: float, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for axis, group_name, title in [
        (axes[0], "cross_layer", "Cross-layer joint rank-2"),
        (axes[1], "cross_token", "Cross-token joint rank-2"),
    ]:
        group = frame.loc[frame["group"] == group_name].copy()
        axis.bar(
            np.arange(len(group)),
            group["pooled_flip_rate"],
            color=["#2563eb", "#0f766e", "#ea580c"][: len(group)],
            yerr=np.vstack([
                group["pooled_flip_rate"] - group["pooled_wilson95_low"],
                group["pooled_wilson95_high"] - group["pooled_flip_rate"],
            ]),
            capsize=4,
        )
        axis.set_xticks(np.arange(len(group)))
        axis.set_xticklabels(group["short_label"], rotation=20, ha="right")
        axis.set_title(title)
        axis.set_xlabel("Condition")
        axis.grid(True, axis="y", linestyle=":", linewidth=0.8, alpha=0.5)
        axis.axhline(single_window_rate, color="#1f2937", linestyle="--", linewidth=1.4, label="single-window baseline")
        if group_name == "cross_token":
            axis.axhline(onset_only_rate, color="#7c3aed", linestyle=":", linewidth=1.5, label="onset-only baseline")
        axis.axhline(whole_rate, color="#dc2626", linestyle="-.", linewidth=1.4, label="whole residual ceiling")

    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].set_ylim(0.0, min(1.0, max(whole_rate + 0.08, 0.9)))
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper left", frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_hf_environment()
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    layer_indices = _parse_int_list(args.layers)
    seed_filter = None if args.seed_list is None else set(_parse_int_list(args.seed_list))
    if sorted(layer_indices) != [22, 23, 24]:
        raise ValueError("This formal runner currently expects layers 22,23,24 so outputs stay paper-comparable")

    bundle_dir = Path(args.direction3_bundle)
    seed_dirs = _get_seed_dirs(bundle_dir, args.direction3_seed_subdir, seed_filter=seed_filter)
    if not seed_dirs:
        raise ValueError(f"No seed directories found under {bundle_dir / args.direction3_seed_subdir}")

    model, tokenizer, model_config = load_model_from_config(args.model_config)
    _save_json(output_dir / "model_config_resolved.json", model_config)

    per_seed_results: dict[int, dict[str, Any]] = {}
    layer_metrics_by_seed: dict[str, dict[int, dict[str, Any]]] = {
        "single_window_l23": {},
        "joint_window_l23_l24": {},
        "joint_window_l22_l23_l24": {},
    }
    token_metrics_by_seed: dict[str, dict[int, dict[str, Any]]] = {
        "token_onset_only_l23": {},
        "token_onset_minus1_plus_onset_l23": {},
        "token_onset_plus_onsetplus1_l23": {},
    }
    whole_by_seed: dict[int, dict[str, Any]] = {}

    for seed_dir in seed_dirs:
        seed = int(seed_dir.name.split("_")[-1])
        seed_output_dir = output_dir / f"seed_{seed}"
        seed_summary_path = seed_output_dir / "summary.json"
        if seed_summary_path.exists():
            seed_result = _load_json(seed_summary_path)
        else:
            seed_output_dir.mkdir(parents=True, exist_ok=True)
            seed_result = _run_seed(
                model,
                tokenizer,
                seed_dir=seed_dir,
                layer_indices=layer_indices,
                target_layer=args.target_layer,
                batch_size=args.batch_size,
                bootstrap_samples=args.bootstrap_samples,
            )
            _save_json(seed_summary_path, seed_result)

        per_seed_results[seed] = seed_result
        for condition_name, metrics in seed_result["layer_conditions"].items():
            layer_metrics_by_seed[condition_name][seed] = metrics
        for condition_name, metrics in seed_result["token_conditions"].items():
            token_metrics_by_seed[condition_name][seed] = metrics
        whole_by_seed[seed] = seed_result["whole_residual_l23_window"]

    aggregate_layer = {
        condition_name: _pooled_metrics(metrics, bootstrap_samples=args.bootstrap_samples, seed_anchor=1000 + index)
        for index, (condition_name, metrics) in enumerate(layer_metrics_by_seed.items())
    }
    aggregate_token = {
        condition_name: _pooled_metrics(metrics, bootstrap_samples=args.bootstrap_samples, seed_anchor=2000 + index)
        for index, (condition_name, metrics) in enumerate(token_metrics_by_seed.items())
    }
    aggregate_whole = _pooled_metrics(whole_by_seed, bootstrap_samples=args.bootstrap_samples, seed_anchor=3000)

    single_window_rate = aggregate_layer["single_window_l23"]["pooled_flip_rate"]
    onset_only_rate = aggregate_token["token_onset_only_l23"]["pooled_flip_rate"]
    whole_rate = aggregate_whole["pooled_flip_rate"]

    comparisons = {
        "joint_window_l23_l24_vs_single_window": _aggregate_comparison(
            layer_metrics_by_seed["single_window_l23"],
            layer_metrics_by_seed["joint_window_l23_l24"],
            bootstrap_samples=args.bootstrap_samples,
            seed_anchor=4001,
        ),
        "joint_window_l22_l23_l24_vs_single_window": _aggregate_comparison(
            layer_metrics_by_seed["single_window_l23"],
            layer_metrics_by_seed["joint_window_l22_l23_l24"],
            bootstrap_samples=args.bootstrap_samples,
            seed_anchor=4002,
        ),
        "token_onset_minus1_plus_onset_vs_onset_only": _aggregate_comparison(
            token_metrics_by_seed["token_onset_only_l23"],
            token_metrics_by_seed["token_onset_minus1_plus_onset_l23"],
            bootstrap_samples=args.bootstrap_samples,
            seed_anchor=4003,
        ),
        "token_onset_plus_onsetplus1_vs_onset_only": _aggregate_comparison(
            token_metrics_by_seed["token_onset_only_l23"],
            token_metrics_by_seed["token_onset_plus_onsetplus1_l23"],
            bootstrap_samples=args.bootstrap_samples,
            seed_anchor=4004,
        ),
    }

    stop_loss_threshold = single_window_rate + args.stop_loss_abs_gain
    best_cross_layer = max(
        aggregate_layer["joint_window_l23_l24"]["pooled_flip_rate"],
        aggregate_layer["joint_window_l22_l23_l24"]["pooled_flip_rate"],
    )
    best_cross_token = max(
        aggregate_token["token_onset_minus1_plus_onset_l23"]["pooled_flip_rate"],
        aggregate_token["token_onset_plus_onsetplus1_l23"]["pooled_flip_rate"],
    )
    stop_loss_triggered = best_cross_layer <= stop_loss_threshold and best_cross_token <= stop_loss_threshold

    rows = [
        {
            "group": "cross_layer",
            "condition": "single_window_l23",
            "short_label": "L23 window",
            "layers": "L23",
            "tokens": "answer_onset->end",
            **aggregate_layer["single_window_l23"],
            "vs_single_window": 0.0,
        },
        {
            "group": "cross_layer",
            "condition": "joint_window_l23_l24",
            "short_label": "L23+L24",
            "layers": "L23+L24",
            "tokens": "answer_onset->end",
            **aggregate_layer["joint_window_l23_l24"],
            "vs_single_window": comparisons["joint_window_l23_l24_vs_single_window"]["delta_rate"],
        },
        {
            "group": "cross_layer",
            "condition": "joint_window_l22_l23_l24",
            "short_label": "L22-L24",
            "layers": "L22+L23+L24",
            "tokens": "answer_onset->end",
            **aggregate_layer["joint_window_l22_l23_l24"],
            "vs_single_window": comparisons["joint_window_l22_l23_l24_vs_single_window"]["delta_rate"],
        },
        {
            "group": "cross_token",
            "condition": "token_onset_only_l23",
            "short_label": "onset only",
            "layers": "L23",
            "tokens": "{0}",
            **aggregate_token["token_onset_only_l23"],
            "vs_single_window": aggregate_token["token_onset_only_l23"]["pooled_flip_rate"] - single_window_rate,
        },
        {
            "group": "cross_token",
            "condition": "token_onset_minus1_plus_onset_l23",
            "short_label": "onset-1,onset",
            "layers": "L23",
            "tokens": "{-1,0}",
            **aggregate_token["token_onset_minus1_plus_onset_l23"],
            "vs_single_window": aggregate_token["token_onset_minus1_plus_onset_l23"]["pooled_flip_rate"] - single_window_rate,
        },
        {
            "group": "cross_token",
            "condition": "token_onset_plus_onsetplus1_l23",
            "short_label": "onset,onset+1",
            "layers": "L23",
            "tokens": "{0,+1}",
            **aggregate_token["token_onset_plus_onsetplus1_l23"],
            "vs_single_window": aggregate_token["token_onset_plus_onsetplus1_l23"]["pooled_flip_rate"] - single_window_rate,
        },
        {
            "group": "controls",
            "condition": "whole_residual_l23_window",
            "short_label": "whole residual",
            "layers": "L23",
            "tokens": "answer_onset->end",
            **aggregate_whole,
            "vs_single_window": aggregate_whole["pooled_flip_rate"] - single_window_rate,
        },
    ]
    aggregate_frame = pd.DataFrame(rows)

    aggregate_dir = output_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    aggregate_csv_path = aggregate_dir / "aggregate_condition_rows.csv"
    aggregate_frame.to_csv(aggregate_csv_path, index=False)
    figure_path = aggregate_dir / "aggregate_multisite_ceiling.png"
    _plot_aggregate(
        aggregate_frame.loc[aggregate_frame["group"] != "controls"].copy(),
        single_window_rate=single_window_rate,
        onset_only_rate=onset_only_rate,
        whole_rate=whole_rate,
        output_path=figure_path,
    )

    markdown_rows = []
    for _, row in aggregate_frame.iterrows():
        markdown_rows.append(
            [
                str(row["short_label"]),
                str(row["layers"]),
                str(row["tokens"]),
                _format_float(row["pooled_flip_rate"]),
                _format_float(row["vs_single_window"], digits=3),
            ]
        )
    table_markdown = _render_markdown_table(
        ["Intervention", "Layers", "Tokens", "Flip rate", "vs single-window"],
        markdown_rows,
    )
    note_lines = [
        "# Multi-Site Ceiling Test",
        "",
        f"- Reference Direction 3 bundle: {bundle_dir}",
        f"- Model config: {args.model_config}",
        f"- Seeds: {', '.join(str(seed) for seed in sorted(per_seed_results))}",
        f"- Canonical single-window baseline: {single_window_rate:.3f}",
        f"- Whole-residual ceiling: {whole_rate:.3f}",
        f"- Stop-loss threshold: {stop_loss_threshold:.3f}",
        "",
        "## Aggregate Table",
        "",
        table_markdown,
        "",
        "## Token Neighborhood",
        "",
        f"- The token-axis test uses explicit offsets around `answer_start` under the Gemma chat template, not the older onset-to-end window shorthand.",
        f"- Example decoded neighborhood: {per_seed_results[sorted(per_seed_results)[0]]['token_neighborhood']['decoded_window']}",
        "",
        "## Interpretation Gate",
        "",
        f"- Best cross-layer pooled flip: {best_cross_layer:.3f}",
        f"- Best cross-token pooled flip: {best_cross_token:.3f}",
        f"- Stop-loss triggered: {stop_loss_triggered}",
        "",
        f"- Aggregate plot: {figure_path}",
        f"- Aggregate CSV: {aggregate_csv_path}",
    ]
    note_path = output_dir / "multisite_ceiling_note.md"
    note_path.write_text("\n".join(note_lines) + "\n", encoding="utf-8")

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _get_git_commit(),
        "direction3_bundle": str(bundle_dir),
        "model_config": args.model_config,
        "layers": layer_indices,
        "target_layer": int(args.target_layer),
        "whole_residual": aggregate_whole,
        "aggregate_layer_conditions": aggregate_layer,
        "aggregate_token_conditions": aggregate_token,
        "aggregate_comparisons": comparisons,
        "stop_loss": {
            "threshold": float(stop_loss_threshold),
            "best_cross_layer": float(best_cross_layer),
            "best_cross_token": float(best_cross_token),
            "triggered": bool(stop_loss_triggered),
        },
        "per_seed": per_seed_results,
        "paper_artifacts": {
            "aggregate_csv": str(aggregate_csv_path),
            "aggregate_plot": str(figure_path),
            "note": str(note_path),
        },
    }
    _save_json(output_dir / "summary.json", summary)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "single_window_rate": single_window_rate,
                "whole_residual_rate": whole_rate,
                "best_cross_layer": best_cross_layer,
                "best_cross_token": best_cross_token,
                "stop_loss_triggered": stop_loss_triggered,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
