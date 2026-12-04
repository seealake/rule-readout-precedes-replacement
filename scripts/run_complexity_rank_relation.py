"""Formal runner for Direction 2: Complexity-Rank Relation.

This runner extends the symbolic rule-switch family to a broader arity sweep and
produces a formal multi-seed bundle with:

- Gate 0 behavioral feasibility
- Phase A answer_onset whole-residual layer sweep
- Phase C PCA rank sweep at the selected onset layer
- Effective-rank and saturation-rank summaries
- Multi-seed bootstrap summaries, fit comparisons, and paper-style artifacts
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from tqdm import tqdm

from src.datasets.ruleswitch.evaluate import parse_answer
from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    estimate_unique_support_size,
    generate_dataset,
    generate_disjoint_random_train_test,
    generate_exhaustive_dataset,
    generate_sample,
    generate_unique_dataset,
    get_symbolic_arity,
    stable_sample_key,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    greedy_decode_until_answer,
    match_same_rule_indices,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.hf_wrapper import _get_hook_module, _get_layers, format_chat_prompt
from src.models.model_configs import load_model_config, load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, paired_tost, wilson_score_interval
from src.runtime import configure_hf_environment


DEFAULT_TASK_VERSIONS = [
    "v2.2_2x2",
    "v2.2",
    "v2.2_4x4",
    "v2.2_5x5",
    "v2.2_6x6",
    "v2.2_7x7",
]
OPTIONAL_TASK_VERSION = "v2.2_8x8"
DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_BASE_RANKS = [1, 2, 3, 4, 6, 8, 12, 16]
DEFAULT_HIGH_RANKS = [24, 32]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the formal complexity-rank relation study")
    parser.add_argument("--model-config", default="gemma3_4b_it", help="Model config name or YAML path")
    parser.add_argument(
        "--task-versions",
        default=",".join(DEFAULT_TASK_VERSIONS),
        help="Comma-separated symbolic task versions to evaluate",
    )
    parser.add_argument("--include-8x8", action="store_true", help="Also evaluate the optional 8x8 task")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="Comma-separated split seeds")
    parser.add_argument("--train-samples", type=int, default=1000, help="Requested train sample count")
    parser.add_argument("--test-samples", type=int, default=90, help="Requested test sample count")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for plain generation calls")
    parser.add_argument("--prompt-variant", default="output", help="Prompt boundary variant")
    parser.add_argument("--template-variant", default="t1_current", help="Prompt template variant")
    parser.add_argument("--phase-a-layer-start", type=int, default=16, help="Inclusive Phase A sweep start layer")
    parser.add_argument("--phase-a-layer-end", type=int, default=33, help="Inclusive Phase A sweep end layer")
    parser.add_argument(
        "--rank-grid",
        default=",".join(str(rank) for rank in DEFAULT_BASE_RANKS),
        help="Comma-separated base rank grid for Phase C",
    )
    parser.add_argument(
        "--high-rank-grid",
        default=",".join(str(rank) for rank in DEFAULT_HIGH_RANKS),
        help="Comma-separated extra ranks for larger arities",
    )
    parser.add_argument(
        "--high-rank-min-arity",
        type=int,
        default=6,
        help="Append high-rank grid for arities at or above this value",
    )
    parser.add_argument(
        "--effective-rank-threshold",
        type=float,
        default=0.8,
        help="Effective-rank threshold as a fraction of whole-residual flip",
    )
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=0.5,
        help="Operational-onset threshold on whole-residual flip",
    )
    parser.add_argument(
        "--gate-rule-acc-threshold",
        type=float,
        default=0.9,
        help="Gate 0 accuracy threshold for Rule 1 and Rule 2 prompts",
    )
    parser.add_argument(
        "--gate-change-threshold",
        type=float,
        default=0.5,
        help="Gate 0 counterfactual output-change threshold",
    )
    parser.add_argument(
        "--tost-margin",
        type=float,
        default=0.05,
        help="Absolute flip-rate equivalence margin for paired TOST",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=5000,
        help="Bootstrap draws for aggregate confidence intervals",
    )
    parser.add_argument(
        "--boundary-bootstrap-samples",
        type=int,
        default=5000,
        help="Bootstrap draws for cross-arity boundary invariance",
    )
    parser.add_argument("--output-root", default="runs/complexity_rank_relation", help="Root directory for outputs")
    parser.add_argument("--resume-dir", default=None, help="Existing output directory to resume")
    parser.add_argument("--rerun-existing", action="store_true", help="Recompute condition outputs even if present")
    return parser.parse_args()


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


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


def _prepare_output_root(args: argparse.Namespace) -> Path:
    if args.resume_dir:
        root = Path(args.resume_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root
    root = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _task_label(task_version: str) -> str:
    arity = get_symbolic_arity(task_version)
    if arity is None:
        return task_version
    return f"{arity}x{arity}"


def _nested_field(sample: dict[str, Any], dotted_key: str) -> Any:
    value: Any = sample
    for part in dotted_key.split("."):
        value = value[part]
    return value


def _format_ci(summary: dict[str, Any] | None, *, digits: int = 3) -> str:
    if not summary:
        return "NA"
    return f"{summary['mean']:.{digits}f} [{summary['low']:.{digits}f}, {summary['high']:.{digits}f}]"


def _compute_summary_ci(values: list[float] | list[int], *, n_boot: int, seed: int) -> dict[str, Any] | None:
    if not values:
        return None
    return bootstrap_confidence_interval(np.asarray(values, dtype=np.float64), n_boot=n_boot, seed=seed)


def _log2_factorial(arity: int) -> float:
    return float(math.lgamma(arity + 1) / math.log(2))


def _linear_fit(x_values: list[float], y_values: list[float]) -> dict[str, Any] | None:
    if len(x_values) < 2 or len(x_values) != len(y_values):
        return None
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, deg=1)
    prediction = slope * x + intercept
    ss_res = float(np.sum((y - prediction) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-10)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "x": x.tolist(),
        "y": y.tolist(),
        "prediction": prediction.tolist(),
    }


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


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (true_diff @ basis.T) @ basis


def _build_split(
    *,
    task_version: str,
    split_seed: int,
    train_samples: int,
    test_samples: int,
    prompt_variant: str,
    template_variant: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    support_size = estimate_unique_support_size(task_version)
    if support_size >= train_samples + test_samples and support_size > test_samples:
        train_data, test_data, meta = generate_disjoint_random_train_test(
            train_total_samples=train_samples,
            test_samples=test_samples,
            split_seed=split_seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        meta["requested_test_samples"] = int(test_samples)
        meta["actual_test_samples"] = len(test_data)
        meta["support_size"] = int(support_size)
        return train_data, test_data, meta

    if support_size > test_samples:
        test_data = generate_unique_dataset(
            n_samples=test_samples,
            seed=split_seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        test_keys = {stable_sample_key(sample) for sample in test_data}
        unique_train_capacity = int(support_size - len(test_keys))

        import random

        rng = random.Random(split_seed + 1)
        unique_train_pool: list[dict[str, Any]] = []
        unique_train_keys: set[tuple[Any, ...]] = set()
        attempts = 0
        max_attempts = max(2000, train_samples * 100)
        while len(unique_train_pool) < unique_train_capacity:
            if attempts >= max_attempts:
                raise RuntimeError(
                    f"Could not sample {unique_train_capacity} disjoint unique train items for {task_version} after {attempts} attempts"
                )
            sample = generate_sample(
                rng,
                sample_index=attempts,
                dataset_seed=split_seed + 1,
                task_version=task_version,
                prompt_variant=prompt_variant,
                template_variant=template_variant,
            )
            attempts += 1
            key = stable_sample_key(sample)
            if key in test_keys or key in unique_train_keys:
                continue
            unique_train_keys.add(key)
            unique_train_pool.append(sample)

        train_data: list[dict[str, Any]] = []
        while len(train_data) < train_samples:
            batch = unique_train_pool.copy()
            rng.shuffle(batch)
            train_data.extend(batch)
        train_data = train_data[:train_samples]

        meta = {
            "mode": "disjoint_random_support_with_train_repeats",
            "support_size": int(support_size),
            "requested_test_samples": int(test_samples),
            "actual_test_samples": len(test_data),
            "train_total_samples": len(train_data),
            "train_unique_samples": len(unique_train_keys),
            "test_unique_samples": len(test_keys),
            "overlap_unique_samples": 0,
            "split_seed": int(split_seed),
            "task_version": task_version,
            "prompt_variant": prompt_variant,
            "template_variant": template_variant,
        }
        return train_data, test_data, meta

    if support_size >= test_samples:
        test_data = generate_unique_dataset(
            n_samples=test_samples,
            seed=split_seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        train_data = generate_dataset(
            n_samples=train_samples,
            seed=split_seed + 1,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        train_keys = {stable_sample_key(sample) for sample in train_data}
        test_keys = {stable_sample_key(sample) for sample in test_data}
        meta = {
            "mode": "random_train_plus_unique_test",
            "support_size": int(support_size),
            "requested_test_samples": int(test_samples),
            "actual_test_samples": len(test_data),
            "train_total_samples": len(train_data),
            "train_unique_samples": len(train_keys),
            "test_unique_samples": len(test_keys),
            "overlap_unique_samples": len(train_keys & test_keys),
            "split_seed": int(split_seed),
            "task_version": task_version,
            "prompt_variant": prompt_variant,
            "template_variant": template_variant,
        }
        return train_data, test_data, meta

    test_data = generate_exhaustive_dataset(
        seed=split_seed,
        task_version=task_version,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    train_data = generate_dataset(
        n_samples=train_samples,
        seed=split_seed + 1,
        task_version=task_version,
        prompt_variant=prompt_variant,
        template_variant=template_variant,
    )
    train_keys = {stable_sample_key(sample) for sample in train_data}
    test_keys = {stable_sample_key(sample) for sample in test_data}
    meta = {
        "mode": "small_support_full_test_overlap_allowed",
        "support_size": int(support_size),
        "requested_test_samples": int(test_samples),
        "actual_test_samples": len(test_data),
        "train_total_samples": len(train_data),
        "train_unique_samples": len(train_keys),
        "test_unique_samples": len(test_keys),
        "overlap_unique_samples": len(train_keys & test_keys),
        "split_seed": int(split_seed),
        "task_version": task_version,
        "prompt_variant": prompt_variant,
        "template_variant": template_variant,
    }
    return train_data, test_data, meta


def _evaluate_prompt_set(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    prompt_key: str,
    answer_key: str,
    batch_size: int,
) -> dict[str, Any]:
    outputs = generate_baseline_outputs(model, tokenizer, dataset, prompt_key=prompt_key, batch_size=batch_size)
    parsed = [
        parse_answer(output, valid_symbols=set(sample["valid_output_symbols"]))
        for output, sample in zip(outputs, dataset)
    ]
    targets = [_nested_field(sample, answer_key) for sample in dataset]
    accuracy = float(np.mean([prediction == target for prediction, target in zip(parsed, targets)])) if targets else 0.0
    return {
        "accuracy": accuracy,
        "outputs": outputs,
        "parsed": parsed,
    }


def _run_gate0(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    batch_size: int,
    rule_acc_threshold: float,
    change_threshold: float,
) -> dict[str, Any]:
    rule1_eval = _evaluate_prompt_set(
        model,
        tokenizer,
        dataset,
        prompt_key="controls.same_rule_prompt",
        answer_key="controls.same_rule_answer",
        batch_size=batch_size,
    )
    rule2_eval = _evaluate_prompt_set(
        model,
        tokenizer,
        dataset,
        prompt_key="prompt",
        answer_key="gold_answer",
        batch_size=batch_size,
    )
    collision_rate = float(np.mean([
        sample["controls"]["same_rule_answer"] == sample["gold_answer"]
        for sample in dataset
    ])) if dataset else 0.0
    cf_output_changed_ratio = float(np.mean([
        base_prediction != switched_prediction
        for base_prediction, switched_prediction in zip(rule1_eval["parsed"], rule2_eval["parsed"])
    ])) if dataset else 0.0
    gate_pass = (
        rule1_eval["accuracy"] >= rule_acc_threshold
        and rule2_eval["accuracy"] >= rule_acc_threshold
        and cf_output_changed_ratio >= change_threshold
    )
    return {
        "n_test": len(dataset),
        "rule1_acc": rule1_eval["accuracy"],
        "rule2_acc": rule2_eval["accuracy"],
        "collision_rate": collision_rate,
        "cf_output_changed_ratio": cf_output_changed_ratio,
        "gate_rule_acc_threshold": float(rule_acc_threshold),
        "gate_change_threshold": float(change_threshold),
        "gate_pass": bool(gate_pass),
        "gate_status": "pass" if gate_pass else "capacity_limited",
    }


def _compute_boundary(rows: list[dict[str, Any]], *, onset_threshold: float) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["layer"])
    if not ordered:
        raise ValueError("Boundary computation requires at least one Phase A row")

    best_row = max(ordered, key=lambda row: (row["flip_to_cf_rate"], -row["layer"]))
    operational_onset_layer = None
    onset_bracket = [None, None]
    largest_jump = {"from_layer": None, "to_layer": ordered[0]["layer"], "delta_flip": 0.0}

    previous_layer = None
    previous_rate = None
    for row in ordered:
        layer = int(row["layer"])
        rate = float(row["flip_to_cf_rate"])
        if operational_onset_layer is None and rate >= onset_threshold:
            operational_onset_layer = layer
            onset_bracket = [previous_layer, layer]
        if previous_rate is not None:
            delta = float(rate - previous_rate)
            if largest_jump["from_layer"] is None or delta > float(largest_jump["delta_flip"]):
                largest_jump = {
                    "from_layer": previous_layer,
                    "to_layer": layer,
                    "delta_flip": delta,
                }
        previous_layer = layer
        previous_rate = rate

    boundary_layer = int(largest_jump["to_layer"]) if largest_jump["to_layer"] is not None else int(best_row["layer"])
    target_layer = int(operational_onset_layer) if operational_onset_layer is not None else boundary_layer
    return {
        "best_layer": int(best_row["layer"]),
        "best_flip_to_cf_rate": float(best_row["flip_to_cf_rate"]),
        "boundary_layer": boundary_layer,
        "operational_onset_layer": operational_onset_layer,
        "onset_bracket": onset_bracket,
        "target_layer": target_layer,
        "largest_jump": largest_jump,
        "onset_threshold": float(onset_threshold),
    }


def _plot_phase_a(rows: list[dict[str, Any]], boundary: dict[str, Any], *, output_path: Path) -> None:
    df = pd.DataFrame(rows).sort_values("layer")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    yerr = np.vstack([
        df["flip_to_cf_rate"] - df["wilson95_low"],
        df["wilson95_high"] - df["flip_to_cf_rate"],
    ])
    ax.errorbar(df["layer"], df["flip_to_cf_rate"], yerr=yerr, fmt="o-", color="#1B4965", capsize=3)
    ax.axvline(boundary["boundary_layer"], color="#C44536", linestyle="--", linewidth=1.5, label=f"boundary=L{boundary['boundary_layer']}")
    if boundary["operational_onset_layer"] is not None:
        ax.axvline(boundary["operational_onset_layer"], color="#5A5A66", linestyle=":", linewidth=1.5, label=f"onset=L{boundary['operational_onset_layer']}")
    ax.axhline(boundary["onset_threshold"], color="#D6A84F", linestyle="--", linewidth=1.2, label=f"threshold={boundary['onset_threshold']:.2f}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title("Phase A answer_onset whole-residual sweep")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _run_phase_a(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    sweep_layers: list[int],
    batch_size: int,
    onset_threshold: float,
    output_dir: Path,
) -> dict[str, Any]:
    baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
    gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
    gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

    rows: list[dict[str, Any]] = []
    for layer_idx in sweep_layers:
        source_sequences = cache_sequence_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            prompt_key="cf_prompt",
            desc=f"Phase A cache L{layer_idx}",
        )
        metrics = run_answer_onset_window_patching(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            source_sequences=source_sequences,
            source_prompt_key="cf_prompt",
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
        )
        successes = int(round(float(metrics["flip_to_cf_rate"]) * int(metrics["n_total"])))
        low, high = wilson_score_interval(successes, int(metrics["n_total"]))
        rows.append(
            {
                "layer": int(layer_idx),
                "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                "cf_preferred_rate": float(metrics["cf_preferred_rate"]),
                "mean_delta_logp": float(metrics["mean_delta_logp"]),
                "std_delta_logp": float(metrics["std_delta_logp"]),
                "n_valid": int(metrics["n_valid"]),
                "n_total": int(metrics["n_total"]),
                "flip_count": successes,
                "wilson95_low": low,
                "wilson95_high": high,
            }
        )
        del source_sequences
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    boundary = _compute_boundary(rows, onset_threshold=onset_threshold)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("layer").to_csv(output_dir / "phase_a_rows.csv", index=False)
    _plot_phase_a(rows, boundary, output_path=output_dir / "phase_a_curve.png")
    result = {
        **boundary,
        "rows": rows,
        "plot_path": str(output_dir / "phase_a_curve.png"),
    }
    _save_json(output_dir / "summary.json", result)
    return result


def _run_same_r2_control(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    target_layer: int,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    pairs = match_same_rule_indices(dataset)
    baseline_outputs = generate_baseline_outputs(model, tokenizer, dataset, batch_size=batch_size)
    source_sequences = cache_sequence_activations(
        model,
        tokenizer,
        dataset,
        layer_idx=target_layer,
        hook_point="resid_post",
        prompt_key="prompt",
        desc=f"2x2 same-R2 cache L{target_layer}",
    )
    layer_module = _get_hook_module(model, target_layer, "resid_post")
    records = []
    n_changed = 0
    n_tested = 0

    for base_index, source_index in tqdm(pairs, desc=f"2x2 same-R2 L{target_layer}", leave=False):
        base_sample = dataset[base_index]
        source_sample = dataset[source_index]
        base_positions = compute_token_positions(base_sample["prompt"], tokenizer)
        source_positions = compute_token_positions(source_sample["prompt"], tokenizer)
        base_start = base_positions.get("answer_start", -1)
        source_start = source_positions.get("answer_start", -1)
        if base_start < 0 or source_start < 0:
            continue

        chat_prompt = format_chat_prompt(base_sample["prompt"], tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        source_hidden = source_sequences[source_index]
        window_len = min(seq_len - base_start, source_hidden.shape[0] - source_start)
        if window_len <= 0:
            continue

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            hidden_new[0, base_start:base_start + window_len] = source_hidden[
                source_start:source_start + window_len
            ].to(hidden.device, dtype=hidden.dtype)
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = set(base_sample["valid_output_symbols"])
        handle = layer_module.register_forward_hook(_hook)
        try:
            text, _ = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
            )
        finally:
            handle.remove()

        parsed = parse_answer(text, valid_symbols=valid_symbols)
        parsed_base = parse_answer(baseline_outputs[base_index], valid_symbols=valid_symbols)
        changed = parsed != parsed_base
        n_changed += int(changed)
        n_tested += 1
        records.append(
            {
                "base_index": int(base_index),
                "source_index": int(source_index),
                "parsed": parsed,
                "parsed_base": parsed_base,
                "changed": bool(changed),
            }
        )

    result = {
        "target_layer": int(target_layer),
        "n_pairs": len(pairs),
        "n_tested": int(n_tested),
        "n_changed": int(n_changed),
        "flip_rate": float(n_changed / n_tested) if n_tested else 0.0,
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_json(output_dir / "summary.json", result)
    return result


def _run_phase_c(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layer: int,
    arity: int,
    batch_size: int,
    base_ranks: list[int],
    high_ranks: list[int],
    high_rank_min_arity: int,
    effective_rank_threshold: float,
    tost_margin: float,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_ranks = list(base_ranks)
    if arity >= high_rank_min_arity:
        requested_ranks.extend(high_ranks)
    requested_ranks = sorted(dict.fromkeys(rank for rank in requested_ranks if rank > 0))

    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase C train L{target_layer}",
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase C test L{target_layer}",
    )
    pca_info = compute_pca_basis(train_base, train_cf, rank=max(requested_ranks))
    basis = pca_info["Vt"]
    available_ranks = [rank for rank in requested_ranks if rank <= basis.shape[0]]
    if not available_ranks:
        raise ValueError(f"No requested Phase C ranks are available at L{target_layer}")

    true_diff = test_cf - test_base
    baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
    gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
    gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")
    whole_residual_sources = cache_sequence_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        prompt_key="cf_prompt",
        desc=f"Phase C whole residual cache L{target_layer}",
    )
    whole_residual = run_answer_onset_window_patching(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        source_sequences=whole_residual_sources,
        source_prompt_key="cf_prompt",
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        return_records=True,
    )
    del whole_residual_sources
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rank_results: dict[str, Any] = {}
    rank_rows = []
    for rank in available_ranks:
        metrics = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, basis[:rank]),
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
            return_records=True,
        )
        successes = int(round(float(metrics["flip_to_cf_rate"]) * int(metrics["n_total"])))
        low, high = wilson_score_interval(successes, int(metrics["n_total"]))
        metrics["wilson95_low"] = low
        metrics["wilson95_high"] = high
        rank_results[f"rank_{rank}"] = metrics
        rank_rows.append(
            {
                "rank": int(rank),
                "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                "cf_preferred_rate": float(metrics["cf_preferred_rate"]),
                "mean_delta_logp": float(metrics["mean_delta_logp"]),
                "n_total": int(metrics["n_total"]),
                "n_valid": int(metrics["n_valid"]),
                "flip_count": successes,
                "wilson95_low": low,
                "wilson95_high": high,
            }
        )

    max_rank = max(available_ranks)
    max_projection = _project_rank_delta(true_diff, basis[:max_rank])
    orthogonal_complement = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        deltas=true_diff - max_projection,
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        return_records=False,
    )

    flip_map = {rank: float(rank_results[f"rank_{rank}"]["flip_to_cf_rate"]) for rank in available_ranks}
    max_rate = max(flip_map.values())
    best_observed_rank = min(rank for rank, rate in flip_map.items() if np.isclose(rate, max_rate))
    whole_residual_flip = float(whole_residual["flip_to_cf_rate"])
    effective_cutoff = effective_rank_threshold * whole_residual_flip
    effective_rank = next((rank for rank in available_ranks if flip_map[rank] >= effective_cutoff), None)
    fit_rank = int(effective_rank if effective_rank is not None else best_observed_rank)
    sub_ceiling = effective_rank is None

    margin_candidate_rank = min(rank for rank, rate in flip_map.items() if max_rate - rate <= tost_margin)

    adjacent_tost_rows = []
    for lower_rank, higher_rank in zip(available_ranks[:-1], available_ranks[1:]):
        lower_binary, higher_binary, common = _align_flip_records(
            rank_results[f"rank_{lower_rank}"]["sample_records"],
            rank_results[f"rank_{higher_rank}"]["sample_records"],
        )
        tost_result = paired_tost(lower_binary, higher_binary, margin=tost_margin)
        adjacent_tost_rows.append(
            {
                "lower_rank": int(lower_rank),
                "higher_rank": int(higher_rank),
                "n_common": int(len(common)),
                "equivalent": bool(tost_result["equivalent"]),
                "tost": tost_result,
            }
        )

    saturation_rank_tost = None
    for index, candidate_rank in enumerate(available_ranks[:-1]):
        trailing_rows = adjacent_tost_rows[index:]
        if trailing_rows and all(row["equivalent"] for row in trailing_rows):
            saturation_rank_tost = int(candidate_rank)
            break

    if saturation_rank_tost is not None:
        saturation_status = "tost_confirmed"
    elif margin_candidate_rank < best_observed_rank:
        saturation_status = "margin_only"
    else:
        saturation_status = "not_reached"

    effective_rank_flip = float(rank_results[f"rank_{fit_rank}"]["flip_to_cf_rate"])
    target_plot_rows = pd.DataFrame(rank_rows).sort_values("rank")
    target_plot_rows.to_csv(output_dir / "rank_rows.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    yerr = np.vstack([
        target_plot_rows["flip_to_cf_rate"] - target_plot_rows["wilson95_low"],
        target_plot_rows["wilson95_high"] - target_plot_rows["flip_to_cf_rate"],
    ])
    ax.errorbar(target_plot_rows["rank"], target_plot_rows["flip_to_cf_rate"], yerr=yerr, fmt="o-", color="#1B4965", capsize=3)
    ax.axhline(whole_residual_flip, color="#C44536", linestyle="--", linewidth=1.5, label=f"whole residual={whole_residual_flip:.3f}")
    ax.axvline(fit_rank, color="#5A5A66", linestyle=":", linewidth=1.5, label=f"effective={fit_rank}")
    if saturation_rank_tost is not None:
        ax.axvline(saturation_rank_tost, color="#D6A84F", linestyle="-.", linewidth=1.5, label=f"saturation={saturation_rank_tost}")
    ax.set_xlabel("Rank")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title(f"Phase C rank sweep at L{target_layer}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(output_dir / "rank_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    result = {
        "target_layer": int(target_layer),
        "requested_ranks": requested_ranks,
        "available_ranks": available_ranks,
        "whole_residual": whole_residual,
        "rank_results": rank_results,
        "rank_rows": rank_rows,
        "orthogonal_complement": orthogonal_complement,
        "explained_variance": pca_info["explained_variance"],
        "effective_rank_threshold": float(effective_rank_threshold),
        "effective_rank_cutoff": float(effective_cutoff),
        "effective_rank": None if effective_rank is None else int(effective_rank),
        "fit_rank": int(fit_rank),
        "effective_rank_flip": effective_rank_flip,
        "sub_ceiling": bool(sub_ceiling),
        "best_observed_rank": int(best_observed_rank),
        "margin_candidate_rank": int(margin_candidate_rank),
        "saturation_rank_tost": saturation_rank_tost,
        "saturation_status": saturation_status,
        "adjacent_tost_rows": adjacent_tost_rows,
        "plot_path": str(output_dir / "rank_curve.png"),
    }
    _save_json(output_dir / "summary.json", result)
    return result


def _release_condition_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_condition(
    model,
    tokenizer,
    *,
    task_version: str,
    split_seed: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    arity = get_symbolic_arity(task_version)
    if arity is None:
        raise ValueError(f"Direction 2 runner only supports symbolic task versions, got {task_version}")

    train_data, test_data, split_meta = _build_split(
        task_version=task_version,
        split_seed=split_seed,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        prompt_variant=args.prompt_variant,
        template_variant=args.template_variant,
    )
    dataset_meta = {
        **split_meta,
        "task_label": _task_label(task_version),
        "train_preview_pair_ids": [sample["pair_id"] for sample in train_data[:5]],
        "test_preview_pair_ids": [sample["pair_id"] for sample in test_data[:5]],
    }
    _save_json(output_dir / "dataset_meta.json", dataset_meta)

    gate0 = _run_gate0(
        model,
        tokenizer,
        test_data,
        batch_size=args.batch_size,
        rule_acc_threshold=args.gate_rule_acc_threshold,
        change_threshold=args.gate_change_threshold,
    )
    gate_dir = output_dir / "gate0"
    _save_json(gate_dir / "summary.json", gate0)

    summary: dict[str, Any] = {
        "task_version": task_version,
        "task_label": _task_label(task_version),
        "arity": int(arity),
        "seed": int(split_seed),
        "dataset_meta": dataset_meta,
        "gate0": gate0,
        "phase_a": None,
        "phase_c": None,
        "same_r2_control": None,
    }

    if gate0["gate_pass"]:
        phase_a_layers = list(range(args.phase_a_layer_start, args.phase_a_layer_end + 1))
        max_layer = len(_get_layers(model)) - 1
        phase_a_layers = [layer for layer in phase_a_layers if 0 <= layer <= max_layer]
        phase_a = _run_phase_a(
            model,
            tokenizer,
            test_data,
            sweep_layers=phase_a_layers,
            batch_size=args.batch_size,
            onset_threshold=args.onset_threshold,
            output_dir=output_dir / "phase_a",
        )
        phase_c = _run_phase_c(
            model,
            tokenizer,
            train_data,
            test_data,
            target_layer=int(phase_a["target_layer"]),
            arity=int(arity),
            batch_size=args.batch_size,
            base_ranks=_parse_int_list(args.rank_grid),
            high_ranks=_parse_int_list(args.high_rank_grid),
            high_rank_min_arity=args.high_rank_min_arity,
            effective_rank_threshold=args.effective_rank_threshold,
            tost_margin=args.tost_margin,
            output_dir=output_dir / "phase_c",
        )
        summary["phase_a"] = phase_a
        summary["phase_c"] = phase_c

        if arity == 2:
            summary["same_r2_control"] = _run_same_r2_control(
                model,
                tokenizer,
                test_data,
                target_layer=int(phase_a["target_layer"]),
                batch_size=args.batch_size,
                output_dir=output_dir / "same_r2_control",
            )

    _save_json(summary_path, summary)
    _release_condition_memory()
    return summary


def _flatten_per_seed_rows(condition_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for summary in condition_summaries:
        row = {
            "task_version": summary["task_version"],
            "task_label": summary["task_label"],
            "arity": summary["arity"],
            "seed": summary["seed"],
            "split_mode": summary["dataset_meta"]["mode"],
            "actual_test_samples": summary["dataset_meta"]["actual_test_samples"],
            "gate_status": summary["gate0"]["gate_status"],
            "gate_pass": summary["gate0"]["gate_pass"],
            "rule1_acc": summary["gate0"]["rule1_acc"],
            "rule2_acc": summary["gate0"]["rule2_acc"],
            "cf_output_changed_ratio": summary["gate0"]["cf_output_changed_ratio"],
            "boundary_layer": None,
            "operational_onset_layer": None,
            "target_layer": None,
            "whole_residual_flip": None,
            "effective_rank": None,
            "fit_rank": None,
            "effective_rank_flip": None,
            "best_observed_rank": None,
            "margin_candidate_rank": None,
            "saturation_rank_tost": None,
            "saturation_status": None,
            "sub_ceiling": None,
            "same_r2_flip_rate": None,
        }
        if summary["phase_a"] is not None:
            row.update(
                {
                    "boundary_layer": summary["phase_a"]["boundary_layer"],
                    "operational_onset_layer": summary["phase_a"]["operational_onset_layer"],
                    "target_layer": summary["phase_a"]["target_layer"],
                }
            )
        if summary["phase_c"] is not None:
            row.update(
                {
                    "whole_residual_flip": summary["phase_c"]["whole_residual"]["flip_to_cf_rate"],
                    "effective_rank": summary["phase_c"]["effective_rank"],
                    "fit_rank": summary["phase_c"]["fit_rank"],
                    "effective_rank_flip": summary["phase_c"]["effective_rank_flip"],
                    "best_observed_rank": summary["phase_c"]["best_observed_rank"],
                    "margin_candidate_rank": summary["phase_c"]["margin_candidate_rank"],
                    "saturation_rank_tost": summary["phase_c"]["saturation_rank_tost"],
                    "saturation_status": summary["phase_c"]["saturation_status"],
                    "sub_ceiling": summary["phase_c"]["sub_ceiling"],
                }
            )
        if summary["same_r2_control"] is not None:
            row["same_r2_flip_rate"] = summary["same_r2_control"]["flip_rate"]
        rows.append(row)
    return rows


def _aggregate_by_task(
    condition_summaries: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for summary in condition_summaries:
        grouped.setdefault(summary["task_version"], []).append(summary)

    aggregates: dict[str, Any] = {}
    for task_version, summaries in grouped.items():
        ordered = sorted(summaries, key=lambda item: item["seed"])
        pass_summaries = [item for item in ordered if item["gate0"]["gate_pass"]]
        gate_pass_count = len(pass_summaries)
        gate_pass_all = gate_pass_count == len(ordered)
        seed_anchor = 1000 + int(get_symbolic_arity(task_version) or 0)

        boundary_values = [int(item["phase_a"]["boundary_layer"]) for item in pass_summaries if item["phase_a"] is not None]
        effective_rank_values = [
            int(item["phase_c"]["effective_rank"]) for item in pass_summaries
            if item["phase_c"] is not None and item["phase_c"]["effective_rank"] is not None
        ]
        fit_rank_values = [int(item["phase_c"]["fit_rank"]) for item in pass_summaries if item["phase_c"] is not None]
        effective_rank_flip_values = [float(item["phase_c"]["effective_rank_flip"]) for item in pass_summaries if item["phase_c"] is not None]
        whole_residual_values = [float(item["phase_c"]["whole_residual"]["flip_to_cf_rate"]) for item in pass_summaries if item["phase_c"] is not None]
        same_r2_values = [float(item["same_r2_control"]["flip_rate"]) for item in pass_summaries if item["same_r2_control"] is not None]
        same_r2_summary = _compute_summary_ci(same_r2_values, n_boot=bootstrap_samples, seed=seed_anchor + 9)
        tiny_support_special_case = any(
            item["dataset_meta"]["mode"] == "small_support_full_test_overlap_allowed"
            for item in ordered
        )
        high_same_r2_control = same_r2_summary is not None and float(same_r2_summary["mean"]) >= 0.5
        fit_exclusion_reason = None
        if not gate_pass_all:
            fit_exclusion_reason = "gate_failed"
        elif tiny_support_special_case and high_same_r2_control:
            fit_exclusion_reason = "tiny_support_high_same_r2_control"

        summary_payload = {
            "task_version": task_version,
            "task_label": _task_label(task_version),
            "arity": int(get_symbolic_arity(task_version) or -1),
            "n_seeds": len(ordered),
            "gate_pass_count": gate_pass_count,
            "gate_pass_all": bool(gate_pass_all),
            "included_in_fit": fit_exclusion_reason is None,
            "fit_exclusion_reason": fit_exclusion_reason,
            "tiny_support_special_case": bool(tiny_support_special_case),
            "high_same_r2_control": bool(high_same_r2_control),
            "seed_summaries": ordered,
            "rule1_acc": _compute_summary_ci([float(item["gate0"]["rule1_acc"]) for item in ordered], n_boot=bootstrap_samples, seed=seed_anchor + 1),
            "rule2_acc": _compute_summary_ci([float(item["gate0"]["rule2_acc"]) for item in ordered], n_boot=bootstrap_samples, seed=seed_anchor + 2),
            "cf_output_changed_ratio": _compute_summary_ci([float(item["gate0"]["cf_output_changed_ratio"]) for item in ordered], n_boot=bootstrap_samples, seed=seed_anchor + 3),
            "boundary_layer": _compute_summary_ci(boundary_values, n_boot=bootstrap_samples, seed=seed_anchor + 4),
            "effective_rank": _compute_summary_ci(effective_rank_values, n_boot=bootstrap_samples, seed=seed_anchor + 5),
            "fit_rank": _compute_summary_ci(fit_rank_values, n_boot=bootstrap_samples, seed=seed_anchor + 6),
            "effective_rank_flip": _compute_summary_ci(effective_rank_flip_values, n_boot=bootstrap_samples, seed=seed_anchor + 7),
            "whole_residual_flip": _compute_summary_ci(whole_residual_values, n_boot=bootstrap_samples, seed=seed_anchor + 8),
            "same_r2_flip_rate": same_r2_summary,
            "effective_rank_missing_count": sum(
                1
                for item in pass_summaries
                if item["phase_c"] is not None and item["phase_c"]["effective_rank"] is None
            ),
            "sub_ceiling_any": any(
                bool(item["phase_c"]["sub_ceiling"]) for item in pass_summaries if item["phase_c"] is not None
            ),
            "saturation_statuses": [item["phase_c"]["saturation_status"] for item in pass_summaries if item["phase_c"] is not None],
        }
        aggregates[task_version] = summary_payload

    return aggregates


def _bootstrap_boundary_invariance(
    aggregates: dict[str, Any],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    included = [payload for payload in aggregates.values() if payload["included_in_fit"] and payload["boundary_layer"] is not None]
    if len(included) < 2:
        return {
            "n_boot": int(n_boot),
            "n_arities": len(included),
            "exact_invariance_rate": None,
            "within_one_layer_rate": None,
            "range_summary": None,
        }

    rng = np.random.default_rng(seed)
    per_arity_values = {
        payload["arity"]: [
            int(seed_summary["phase_a"]["boundary_layer"])
            for seed_summary in payload["seed_summaries"]
            if seed_summary["phase_a"] is not None
        ]
        for payload in included
    }

    ranges = []
    for _ in range(n_boot):
        sampled = []
        for arity in sorted(per_arity_values):
            values = per_arity_values[arity]
            sampled.append(values[int(rng.integers(0, len(values)))])
        ranges.append(int(max(sampled) - min(sampled)))

    ranges_array = np.asarray(ranges, dtype=np.float64)
    return {
        "n_boot": int(n_boot),
        "n_arities": len(included),
        "exact_invariance_rate": float(np.mean(ranges_array == 0)),
        "within_one_layer_rate": float(np.mean(ranges_array <= 1)),
        "range_summary": bootstrap_confidence_interval(ranges_array, n_boot=max(500, min(2000, n_boot)), seed=seed + 1),
        "per_arity_boundaries": per_arity_values,
    }


def _fit_complexity_relation(aggregates: dict[str, Any]) -> dict[str, Any]:
    included = [payload for payload in aggregates.values() if payload["included_in_fit"] and payload["fit_rank"] is not None]
    if len(included) < 2:
        return {
            "rows": [],
            "fit_vs_arity": None,
            "fit_vs_log2_factorial": None,
        }

    rows = []
    for payload in sorted(included, key=lambda item: item["arity"]):
        fit_rank_mean = float(payload["fit_rank"]["mean"])
        rows.append(
            {
                "task_version": payload["task_version"],
                "task_label": payload["task_label"],
                "arity": int(payload["arity"]),
                "log2_factorial": _log2_factorial(int(payload["arity"])),
                "fit_rank_mean": fit_rank_mean,
                "fit_rank_low": float(payload["fit_rank"]["low"]),
                "fit_rank_high": float(payload["fit_rank"]["high"]),
                "sub_ceiling_any": bool(payload["sub_ceiling_any"]),
            }
        )

    arity_x = [row["arity"] for row in rows]
    complexity_x = [row["log2_factorial"] for row in rows]
    y_values = [row["fit_rank_mean"] for row in rows]
    return {
        "rows": rows,
        "fit_vs_arity": _linear_fit(arity_x, y_values),
        "fit_vs_log2_factorial": _linear_fit(complexity_x, y_values),
    }


def _plot_complexity_figure(fit_summary: dict[str, Any], *, output_path: Path) -> None:
    rows = fit_summary["rows"]
    if len(rows) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, key, xlabel, fit_key in [
        (axes[0], "arity", "Arity N", "fit_vs_arity"),
        (axes[1], "log2_factorial", r"Complexity $\log_2(N!)$", "fit_vs_log2_factorial"),
    ]:
        x_values = np.asarray([row[key] for row in rows], dtype=np.float64)
        y_values = np.asarray([row["fit_rank_mean"] for row in rows], dtype=np.float64)
        yerr = np.vstack([
            y_values - np.asarray([row["fit_rank_low"] for row in rows], dtype=np.float64),
            np.asarray([row["fit_rank_high"] for row in rows], dtype=np.float64) - y_values,
        ])
        markers = ["o" if not row["sub_ceiling_any"] else "s" for row in rows]
        for row, marker, low, high in zip(rows, markers, yerr[0], yerr[1]):
            axis.errorbar(
                [row[key]],
                [row["fit_rank_mean"]],
                yerr=np.asarray([[low], [high]], dtype=np.float64),
                fmt=marker,
                color="#1B4965",
                capsize=3,
            )
            axis.annotate(row["task_label"], (row[key], row["fit_rank_mean"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
        fit_payload = fit_summary[fit_key]
        if fit_payload is not None:
            xs = np.linspace(np.min(x_values), np.max(x_values), 200)
            ys = fit_payload["slope"] * xs + fit_payload["intercept"]
            axis.plot(xs, ys, color="#C44536", linewidth=1.5, linestyle="--")
            axis.set_title(f"$R^2$ = {fit_payload['r2']:.3f}")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Effective rank for fit")
        axis.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_boundary_figure(aggregates: dict[str, Any], *, output_path: Path) -> None:
    rows = [payload for payload in aggregates.values() if payload["boundary_layer"] is not None]
    if len(rows) < 2:
        return
    rows = sorted(rows, key=lambda item: item["arity"])
    x_values = np.asarray([row["arity"] for row in rows], dtype=np.float64)
    y_values = np.asarray([row["boundary_layer"]["mean"] for row in rows], dtype=np.float64)
    yerr = np.vstack([
        y_values - np.asarray([row["boundary_layer"]["low"] for row in rows], dtype=np.float64),
        np.asarray([row["boundary_layer"]["high"] for row in rows], dtype=np.float64) - y_values,
    ])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(x_values, y_values, yerr=yerr, fmt="o-", color="#1B4965", capsize=3)
    for row in rows:
        ax.annotate(row["task_label"], (row["arity"], row["boundary_layer"]["mean"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Arity N")
    ax.set_ylabel("Boundary layer")
    ax.set_title("Boundary layer by arity")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_rank_curves(aggregates: dict[str, Any], *, output_path: Path) -> None:
    rows = [payload for payload in aggregates.values() if payload["gate_pass_count"] > 0]
    if not rows:
        return
    rows = sorted(rows, key=lambda item: item["arity"])
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, max(3.6 * len(rows), 4.0)), sharex=False)
    if len(rows) == 1:
        axes = [axes]

    for axis, payload in zip(axes, rows):
        per_seed_rank_maps: dict[int, list[float]] = {}
        for seed_summary in payload["seed_summaries"]:
            phase_c = seed_summary["phase_c"]
            if phase_c is None:
                continue
            for rank_row in phase_c["rank_rows"]:
                per_seed_rank_maps.setdefault(int(rank_row["rank"]), []).append(float(rank_row["flip_to_cf_rate"]))

        ranks = sorted(per_seed_rank_maps)
        means = [float(np.mean(per_seed_rank_maps[rank])) for rank in ranks]
        lows = []
        highs = []
        for index, rank in enumerate(ranks):
            summary = bootstrap_confidence_interval(per_seed_rank_maps[rank], n_boot=2000, seed=200 + payload["arity"] + index)
            lows.append(float(summary["low"]))
            highs.append(float(summary["high"]))
        yerr = np.vstack([
            np.asarray(means, dtype=np.float64) - np.asarray(lows, dtype=np.float64),
            np.asarray(highs, dtype=np.float64) - np.asarray(means, dtype=np.float64),
        ])

        axis.errorbar(ranks, means, yerr=yerr, fmt="o-", color="#1B4965", capsize=3)
        if payload["whole_residual_flip"] is not None:
            axis.axhline(payload["whole_residual_flip"]["mean"], color="#C44536", linestyle="--", linewidth=1.3)
        if payload["fit_rank"] is not None:
            axis.axvline(payload["fit_rank"]["mean"], color="#5A5A66", linestyle=":", linewidth=1.3)
        axis.set_ylabel("flip_to_cf")
        title = f"{payload['task_label']} | gate {payload['gate_pass_count']}/{payload['n_seeds']}"
        if payload["boundary_layer"] is not None:
            title += f" | boundary {_format_ci(payload['boundary_layer'], digits=2)}"
        axis.set_title(title, fontsize=10)
        axis.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Rank")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_paper_table(aggregates: dict[str, Any], *, output_dir: Path) -> None:
    rows = []
    for payload in sorted(aggregates.values(), key=lambda item: item["arity"]):
        if payload["gate_pass_all"]:
            status = "pass"
        elif payload["gate_pass_count"] == 0:
            status = "capacity_limited"
        else:
            status = f"partial_gate ({payload['gate_pass_count']}/{payload['n_seeds']})"
        rows.append(
            {
                "arity": payload["task_label"],
                "gate_status": status,
                "fit_note": "included" if payload["included_in_fit"] else payload["fit_exclusion_reason"],
                "rule1_acc": _format_ci(payload["rule1_acc"]),
                "rule2_acc": _format_ci(payload["rule2_acc"]),
                "cf_output_changed_ratio": _format_ci(payload["cf_output_changed_ratio"]),
                "boundary_layer": _format_ci(payload["boundary_layer"], digits=2),
                "effective_rank": _format_ci(payload["effective_rank"], digits=2),
                "fit_rank": _format_ci(payload["fit_rank"], digits=2),
                "flip_at_effective_rank": _format_ci(payload["effective_rank_flip"]),
                "whole_residual_flip": _format_ci(payload["whole_residual_flip"]),
                "same_r2_flip_rate": _format_ci(payload["same_r2_flip_rate"]),
                "sub_ceiling_any": payload["sub_ceiling_any"],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "paper_table.csv", index=False)

    headers = list(table.columns)
    markdown_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        markdown_lines.append("| " + " | ".join(str(row[column]) for column in headers) + " |")
    (output_dir / "paper_table.md").write_text("\n".join(markdown_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_hf_environment()

    task_versions = [item.strip() for item in args.task_versions.split(",") if item.strip()]
    if args.include_8x8 and OPTIONAL_TASK_VERSION not in task_versions:
        task_versions.append(OPTIONAL_TASK_VERSION)
    seeds = _parse_int_list(args.seeds)
    output_root = _prepare_output_root(args)
    condition_specs = [
        (task_version, split_seed, output_root / "conditions" / _task_label(task_version) / f"seed_{split_seed}")
        for task_version in task_versions
        for split_seed in seeds
    ]

    condition_summaries: list[dict[str, Any]] = []
    pending_specs: list[tuple[str, int, Path]] = []
    for task_version, split_seed, condition_dir in condition_specs:
        summary_path = condition_dir / "summary.json"
        if summary_path.exists() and not args.rerun_existing:
            condition_summaries.append(_load_json(summary_path))
        else:
            pending_specs.append((task_version, split_seed, condition_dir))

    model = None
    tokenizer = None
    model_config: dict[str, Any] = load_model_config(args.model_config)
    if pending_specs:
        model, tokenizer, model_config = load_model_from_config(args.model_config)

    config = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _get_git_commit(),
        "model_config": model_config,
        "task_versions": task_versions,
        "seeds": seeds,
        "train_samples": args.train_samples,
        "test_samples": args.test_samples,
        "batch_size": args.batch_size,
        "prompt_variant": args.prompt_variant,
        "template_variant": args.template_variant,
        "phase_a_layer_start": args.phase_a_layer_start,
        "phase_a_layer_end": args.phase_a_layer_end,
        "rank_grid": _parse_int_list(args.rank_grid),
        "high_rank_grid": _parse_int_list(args.high_rank_grid),
        "high_rank_min_arity": args.high_rank_min_arity,
        "effective_rank_threshold": args.effective_rank_threshold,
        "onset_threshold": args.onset_threshold,
        "gate_rule_acc_threshold": args.gate_rule_acc_threshold,
        "gate_change_threshold": args.gate_change_threshold,
        "tost_margin": args.tost_margin,
        "bootstrap_samples": args.bootstrap_samples,
        "boundary_bootstrap_samples": args.boundary_bootstrap_samples,
        "output_dir": str(output_root),
    }
    _save_json(output_root / "config_resolved.json", config)

    for task_version, split_seed, condition_dir in pending_specs:
        summary = _run_condition(
            model,
            tokenizer,
            task_version=task_version,
            split_seed=split_seed,
            args=args,
            output_dir=condition_dir,
        )
        condition_summaries.append(summary)

    condition_summaries = sorted(condition_summaries, key=lambda item: (int(item["arity"]), int(item["seed"])))

    per_seed_rows = _flatten_per_seed_rows(condition_summaries)
    per_seed_df = pd.DataFrame(per_seed_rows).sort_values(["arity", "seed"])
    per_seed_df.to_csv(output_root / "per_seed_summary.csv", index=False)

    aggregates = _aggregate_by_task(condition_summaries, bootstrap_samples=args.bootstrap_samples)
    aggregate_rows = []
    for payload in sorted(aggregates.values(), key=lambda item: item["arity"]):
        aggregate_rows.append(
            {
                "task_version": payload["task_version"],
                "task_label": payload["task_label"],
                "arity": payload["arity"],
                "gate_pass_count": payload["gate_pass_count"],
                "gate_pass_all": payload["gate_pass_all"],
                "included_in_fit": payload["included_in_fit"],
                "fit_exclusion_reason": payload["fit_exclusion_reason"],
                "rule1_acc_mean": None if payload["rule1_acc"] is None else payload["rule1_acc"]["mean"],
                "rule2_acc_mean": None if payload["rule2_acc"] is None else payload["rule2_acc"]["mean"],
                "cf_output_changed_ratio_mean": None if payload["cf_output_changed_ratio"] is None else payload["cf_output_changed_ratio"]["mean"],
                "boundary_layer_mean": None if payload["boundary_layer"] is None else payload["boundary_layer"]["mean"],
                "effective_rank_mean": None if payload["effective_rank"] is None else payload["effective_rank"]["mean"],
                "fit_rank_mean": None if payload["fit_rank"] is None else payload["fit_rank"]["mean"],
                "effective_rank_flip_mean": None if payload["effective_rank_flip"] is None else payload["effective_rank_flip"]["mean"],
                "whole_residual_flip_mean": None if payload["whole_residual_flip"] is None else payload["whole_residual_flip"]["mean"],
                "same_r2_flip_rate_mean": None if payload["same_r2_flip_rate"] is None else payload["same_r2_flip_rate"]["mean"],
                "sub_ceiling_any": payload["sub_ceiling_any"],
            }
        )
    pd.DataFrame(aggregate_rows).sort_values("arity").to_csv(output_root / "aggregate_summary.csv", index=False)

    boundary_invariance = _bootstrap_boundary_invariance(
        aggregates,
        n_boot=args.boundary_bootstrap_samples,
        seed=20260411,
    )
    _save_json(output_root / "boundary_invariance_bootstrap.json", boundary_invariance)

    fit_summary = _fit_complexity_relation(aggregates)
    _save_json(output_root / "complexity_fit_summary.json", fit_summary)
    _plot_complexity_figure(fit_summary, output_path=output_root / "complexity_fit_figure.png")
    _plot_boundary_figure(aggregates, output_path=output_root / "boundary_by_arity.png")
    _plot_rank_curves(aggregates, output_path=output_root / "stacked_rank_curves.png")
    _write_paper_table(aggregates, output_dir=output_root)

    final_summary = {
        "config": config,
        "conditions": condition_summaries,
        "aggregates": aggregates,
        "boundary_invariance_bootstrap": boundary_invariance,
        "fit_summary": fit_summary,
        "artifacts": {
            "per_seed_summary_csv": str(output_root / "per_seed_summary.csv"),
            "aggregate_summary_csv": str(output_root / "aggregate_summary.csv"),
            "paper_table_csv": str(output_root / "paper_table.csv"),
            "paper_table_md": str(output_root / "paper_table.md"),
            "complexity_fit_figure": str(output_root / "complexity_fit_figure.png"),
            "boundary_by_arity_figure": str(output_root / "boundary_by_arity.png"),
            "stacked_rank_curves_figure": str(output_root / "stacked_rank_curves.png"),
        },
    }
    _save_json(output_root / "summary.json", final_summary)

    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    _release_condition_memory()


if __name__ == "__main__":
    main()
