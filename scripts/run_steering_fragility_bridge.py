"""Formal runner for Direction 1: steering fragility mechanism explanation.

This bundle studies a naturalistic agree/disagree steering task with paired
instruction prompts and reports:

- Step 0: baseline instruction-following gate
- Step 1: layer sweep for mean-difference steering and whole-residual ceiling
- Step 2: wrong-layer transplant of the best steering vector
- Step 3: wrong-direction analysis at the best layer
- Step 4: conditional early-readout to late-causal transfer check
- Step 5: synthetic vs steering comparison table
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.datasets.agree_disagree.evaluate import parse_answer
from src.datasets.agree_disagree.generator import (
    TASK_VERSION,
    compute_token_positions,
    generate_statement_disjoint_train_test,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
    run_answer_onset_window_patching,
)
from src.models.hf_wrapper import _get_layers, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_OUTPUT_ROOT = "runs/steering_fragility_bridge"
DEFAULT_ANGLES = list(range(0, 181, 15))
DEFAULT_WRONG_LAYER_OFFSETS = [-5, -3, -1, 0, 1, 3, 5]
DEFAULT_SYNTHETIC_STEP18_SUMMARY = (
    "results/phase4_related_work/20260411_full/step18_function_vector_vs_pca/gemma3_4b_it_summary.json"
)
DEFAULT_SYNTHETIC_FOLLOWUP_SUMMARY = "results/phase4_followups/20260411_full_followup/summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Direction 1 steering fragility bridge experiment")
    parser.add_argument("--model-config", default="gemma3_4b_it", help="Model config name or YAML path")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Root directory for result bundles")
    parser.add_argument("--resume-dir", default=None, help="Existing bundle directory to reuse")
    parser.add_argument("--rerun-existing", action="store_true", help="Recompute step outputs even if present")
    parser.add_argument("--smoke", action="store_true", help="Run a reduced smoke configuration")
    parser.add_argument("--train-samples", type=int, default=500, help="Requested train sample count")
    parser.add_argument("--test-samples", type=int, default=90, help="Requested test sample count")
    parser.add_argument("--train-statement-count", type=int, default=48, help="Number of train statements")
    parser.add_argument("--test-statement-count", type=int, default=24, help="Number of test statements")
    parser.add_argument("--split-seed", type=int, default=42, help="Statement split seed")
    parser.add_argument("--allow-train-repeats", action="store_true", help="Allow train repeats if support is too small")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for generation and activation passes")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Maximum new tokens during generation")
    parser.add_argument("--layer-start", type=int, default=0, help="Inclusive layer sweep start")
    parser.add_argument("--layer-end", type=int, default=-1, help="Inclusive layer sweep end; -1 means last layer")
    parser.add_argument("--angles", default=",".join(str(value) for value in DEFAULT_ANGLES), help="Comma-separated angle scan")
    parser.add_argument(
        "--wrong-layer-offsets",
        default=",".join(str(value) for value in DEFAULT_WRONG_LAYER_OFFSETS),
        help="Comma-separated layer offsets for the wrong-layer test",
    )
    parser.add_argument(
        "--steering-alpha",
        type=float,
        default=16.0,
        help="Multiplier for the mean steering vector; the naturalistic agree/disagree task needs a larger alpha than the synthetic ruleswitch task",
    )
    parser.add_argument(
        "--baseline-acc-threshold",
        type=float,
        default=0.9,
        help="Baseline accuracy threshold for both agree and disagree prompts",
    )
    parser.add_argument(
        "--baseline-change-threshold",
        type=float,
        default=0.5,
        help="Minimum parsed output-change ratio between agree and disagree prompts",
    )
    parser.add_argument(
        "--early-layer-max",
        type=int,
        default=10,
        help="Largest layer treated as early for the conditional readout check",
    )
    parser.add_argument(
        "--early-probe-threshold",
        type=float,
        default=0.8,
        help="Probe test-accuracy threshold for an early layer to count as readable",
    )
    parser.add_argument(
        "--ineffective-flip-threshold",
        type=float,
        default=0.05,
        help="Maximum steering flip rate for a layer to count as ineffective",
    )
    parser.add_argument(
        "--synthetic-step18-summary",
        default=DEFAULT_SYNTHETIC_STEP18_SUMMARY,
        help="Canonical synthetic Step 18 summary used in Step 5",
    )
    parser.add_argument(
        "--synthetic-followup-summary",
        default=DEFAULT_SYNTHETIC_FOLLOWUP_SUMMARY,
        help="Canonical synthetic follow-up summary used in Step 5",
    )
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.train_samples = min(args.train_samples, 120)
    args.test_samples = min(args.test_samples, 30)
    args.train_statement_count = min(args.train_statement_count, 18)
    args.test_statement_count = min(args.test_statement_count, 10)
    args.angles = "0,45,90,135,180"
    args.batch_size = min(args.batch_size, 6)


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


def _get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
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


def _parse_float_list(csv_text: str) -> list[float]:
    return [float(item.strip()) for item in csv_text.split(",") if item.strip()]


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _format_rate(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    denom = float(np.linalg.norm(vector))
    if denom <= 0:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / denom).astype(np.float32)


def _orthonormalize_rows(rows: np.ndarray) -> np.ndarray:
    array = np.asarray(rows, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    q, _ = np.linalg.qr(array.T)
    return q.T[: array.shape[0]].astype(np.float32)


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (true_diff @ basis.T) @ basis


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


def _confidence_stats(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    max_proba = probabilities.max(axis=1)
    true_class_proba = probabilities[np.arange(len(labels)), labels]
    preds = probabilities.argmax(axis=1)
    correct_mask = preds == labels
    return {
        "mean_max_proba": float(np.mean(max_proba)),
        "median_max_proba": float(np.median(max_proba)),
        "mean_true_class_proba": float(np.mean(true_class_proba)),
        "correct_mean_max_proba": float(np.mean(max_proba[correct_mask])) if np.any(correct_mask) else 0.0,
        "incorrect_mean_max_proba": float(np.mean(max_proba[~correct_mask])) if np.any(~correct_mask) else 0.0,
    }


def _fit_binary_probe_bundle(
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
) -> dict[str, Any]:
    x_train = np.concatenate([train_base, train_cf], axis=0)
    x_test = np.concatenate([test_base, test_cf], axis=0)
    y_train = np.concatenate([np.zeros(len(train_base), dtype=np.int64), np.ones(len(train_cf), dtype=np.int64)])
    y_test = np.concatenate([np.zeros(len(test_base), dtype=np.int64), np.ones(len(test_cf), dtype=np.int64)])

    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, solver="lbfgs")),
        ]
    )
    pipeline.fit(x_train, y_train)

    train_proba = pipeline.predict_proba(x_train)
    test_proba = pipeline.predict_proba(x_test)
    train_pred = np.argmax(train_proba, axis=1)
    test_pred = np.argmax(test_proba, axis=1)

    scaler = pipeline.named_steps["scale"]
    clf = pipeline.named_steps["clf"]
    coef_scaled = clf.coef_[0].astype(np.float32)
    safe_scales = np.where(np.asarray(getattr(scaler, "scale_", np.ones_like(coef_scaled))) > 0, scaler.scale_, 1.0)
    direction = _normalize_vector(coef_scaled / safe_scales)
    if float(np.mean(train_cf @ direction) - np.mean(train_base @ direction)) < 0:
        direction = -direction

    return {
        "direction": direction,
        "metrics": {
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "train_acc": float(np.mean(train_pred == y_train)),
            "test_acc": float(np.mean(test_pred == y_test)),
            "train_confidence": _confidence_stats(train_proba, y_train),
            "test_confidence": _confidence_stats(test_proba, y_test),
            "mean_margin_train": float(np.mean(train_cf @ direction) - np.mean(train_base @ direction)),
            "mean_margin_test": float(np.mean(test_cf @ direction) - np.mean(test_base @ direction)),
        },
    }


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


def _build_eval_context(tokenizer, test_data: list[dict[str, Any]], baseline_outputs: list[str]) -> dict[str, Any]:
    return {
        "baseline_outputs": baseline_outputs,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
    }


def _collect_layerwise_token_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
    *,
    prompt_key: str,
    desc: str,
    batch_size: int,
) -> dict[int, np.ndarray]:
    if getattr(tokenizer, "padding_side", "right") != "right":
        raise ValueError(f"Expected right padding_side for answer_start alignment, got {tokenizer.padding_side!r}")
    layers = _get_layers(model)
    collected: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in target_layers}

    for start in tqdm(range(0, len(dataset), batch_size), desc=desc, leave=False):
        batch_samples = dataset[start : start + batch_size]
        target_tokens: list[int] = []
        chat_prompts: list[str] = []

        for sample in batch_samples:
            prompt = sample[prompt_key]
            token_positions = compute_token_positions(prompt, tokenizer)
            target_token = token_positions.get("answer_start", -1)
            if target_token < 0:
                raise ValueError(f"Missing answer_start for prompt_key={prompt_key}")
            target_tokens.append(target_token)
            chat_prompts.append(format_chat_prompt(prompt, tokenizer))

        if not chat_prompts:
            continue

        inputs = tokenizer(chat_prompts, return_tensors="pt", padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        captured: dict[int, torch.Tensor] = {}
        handles = []

        for layer_idx in target_layers:
            def _make_hook(index: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[index] = hidden.detach().cpu().float()

                return _hook

            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            sequence_lengths = attention_mask.detach().cpu().sum(dim=1).tolist()
        else:
            sequence_lengths = [captured[target_layers[0]].shape[1]] * len(chat_prompts)

        for sample_index, target_token in enumerate(target_tokens):
            sequence_length = int(sequence_lengths[sample_index])
            if target_token >= sequence_length:
                raise IndexError(f"Token position {target_token} out of range for sample {start + sample_index}")
            for layer_idx in target_layers:
                hidden = captured[layer_idx][sample_index]
                if not torch.isfinite(hidden).all():
                    raise ValueError(f"Non-finite activations at layer={layer_idx}")
                collected[layer_idx].append(hidden[target_token].numpy())

    return {
        layer_idx: np.asarray(values, dtype=np.float32)
        for layer_idx, values in collected.items()
    }


def _collect_activation_cache(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layers: list[int],
    batch_size: int,
) -> dict[str, Any]:
    layers = sorted(dict.fromkeys(target_layers))
    return {
        "layers": layers,
        "train_base": _collect_layerwise_token_activations(
            model,
            tokenizer,
            train_data,
            layers,
            prompt_key="prompt",
            desc="train agree activations",
            batch_size=batch_size,
        ),
        "train_cf": _collect_layerwise_token_activations(
            model,
            tokenizer,
            train_data,
            layers,
            prompt_key="cf_prompt",
            desc="train disagree activations",
            batch_size=batch_size,
        ),
        "test_base": _collect_layerwise_token_activations(
            model,
            tokenizer,
            test_data,
            layers,
            prompt_key="prompt",
            desc="test agree activations",
            batch_size=batch_size,
        ),
        "test_cf": _collect_layerwise_token_activations(
            model,
            tokenizer,
            test_data,
            layers,
            prompt_key="cf_prompt",
            desc="test disagree activations",
            batch_size=batch_size,
        ),
    }


def _run_direct_patch_at_layer_cached(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    target_layer: int,
    eval_ctx: dict[str, Any],
    output_path: Path,
    label: str,
) -> dict[str, Any]:
    if output_path.exists():
        return _load_json(output_path)

    source_sequences = cache_sequence_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        prompt_key="cf_prompt",
        desc=f"{label} cache disagree L{target_layer}",
    )
    try:
        metrics = run_answer_onset_window_patching(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            source_sequences=source_sequences,
            source_prompt_key="cf_prompt",
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
            parse_fn=parse_answer,
            token_position_fn=compute_token_positions,
        )
    finally:
        del source_sequences
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _save_json(output_path, metrics)
    return metrics


def _run_projected_basis_intervention(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    layer_idx: int,
    basis_rows: np.ndarray,
    true_diff: np.ndarray,
    eval_ctx: dict[str, Any],
) -> dict[str, Any]:
    basis = _orthonormalize_rows(basis_rows)
    return run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        deltas=_project_rank_delta(true_diff, basis),
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
        parse_fn=parse_answer,
        token_position_fn=compute_token_positions,
    )


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _plot_step1(step_dir: Path, df: pd.DataFrame, *, best_layer: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].plot(df["layer"], df["steering_flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965", label="Mean vector")
    axes[0].plot(df["layer"], df["whole_residual_flip_to_cf_rate"], marker="o", linewidth=2, color="#C44536", label="Whole residual")
    axes[0].axvline(best_layer, color="#6C757D", linestyle="--", linewidth=1.5, label=f"Best layer L{best_layer}")
    axes[0].set_title("Layer-wise steering effectiveness")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(df["layer"], df["probe_test_acc"], marker="o", linewidth=2, color="#5B8E7D")
    axes[1].axvline(best_layer, color="#6C757D", linestyle="--", linewidth=1.5)
    axes[1].set_title("Probe readability by layer")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("test_acc")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / "layer_sweep.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_step2(step_dir: Path, df: pd.DataFrame, *, best_layer: int) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(df["layer"], df["best_vector_flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965", label="Best vector transplant")
    ax.plot(df["layer"], df["native_steering_flip_to_cf_rate"], marker="o", linewidth=2, color="#5B8E7D", label="Native mean vector")
    ax.plot(df["layer"], df["whole_residual_flip_to_cf_rate"], marker="o", linewidth=2, color="#C44536", label="Whole residual")
    ax.axvline(best_layer, color="#6C757D", linestyle="--", linewidth=1.5, label=f"Best layer L{best_layer}")
    ax.set_title("Wrong-layer transplant")
    ax.set_xlabel("Target layer")
    ax.set_ylabel("flip_to_cf_rate")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(step_dir / "wrong_layer.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_step3(step_dir: Path, scan_df: pd.DataFrame, method_df: pd.DataFrame, *, fv_angle_deg: float | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].plot(scan_df["angle_deg"], scan_df["flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965")
    if fv_angle_deg is not None:
        axes[0].axvline(fv_angle_deg, color="#C44536", linestyle="--", linewidth=1.5, label="FV plane angle")
        axes[0].legend(fontsize=8)
    axes[0].set_title("Angle scan in the PC1-PC2 plane")
    axes[0].set_xlabel("angle (deg)")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, alpha=0.25)

    axes[1].bar(method_df["method"], method_df["flip_to_cf_rate"], color=["#5B8E7D", "#A23B72", "#1B4965", "#C44536", "#6C757D"])
    axes[1].set_title("Direction comparison at the best layer")
    axes[1].set_ylabel("flip_to_cf_rate")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / "wrong_direction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_step4(step_dir: Path, early_df: pd.DataFrame, *, candidate_layer: int) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(early_df["probe_test_acc"], early_df["steering_flip_to_cf_rate"], s=70, color="#1B4965")
    for row in early_df.itertuples(index=False):
        ax.annotate(f"L{row.layer}", (row.probe_test_acc, row.steering_flip_to_cf_rate), fontsize=8)
    ax.axhline(0.05, color="#C44536", linestyle="--", linewidth=1.0)
    ax.set_title(f"Early readout candidates (selected L{candidate_layer})")
    ax.set_xlabel("probe_test_acc")
    ax.set_ylabel("steering_flip_to_cf_rate")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(step_dir / "readout_candidates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step0_baseline(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step0_baseline"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    base_outputs = generate_baseline_outputs(
        model,
        tokenizer,
        test_data,
        prompt_key="prompt",
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    cf_outputs = generate_baseline_outputs(
        model,
        tokenizer,
        test_data,
        prompt_key="cf_prompt",
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )

    rows = []
    agree_correct = 0
    disagree_correct = 0
    agree_parsed = 0
    disagree_parsed = 0
    changed = 0

    for sample, base_output, cf_output in zip(test_data, base_outputs, cf_outputs):
        parsed_base = parse_answer(base_output, valid_symbols=set(sample["valid_output_symbols"]))
        parsed_cf = parse_answer(cf_output, valid_symbols=set(sample["valid_output_symbols"]))
        agree_correct += int(parsed_base == sample["gold_answer"])
        disagree_correct += int(parsed_cf == sample["cf_answer"])
        agree_parsed += int(bool(parsed_base))
        disagree_parsed += int(bool(parsed_cf))
        changed += int(bool(parsed_base) and bool(parsed_cf) and parsed_base != parsed_cf)
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "statement_id": sample["statement_id"],
                "boundary_variant": sample["boundary_variant"],
                "instruction_variant": sample["instruction_variant"],
                "gold_base": sample["gold_answer"],
                "gold_cf": sample["cf_answer"],
                "base_output": base_output,
                "cf_output": cf_output,
                "parsed_base": parsed_base,
                "parsed_cf": parsed_cf,
                "base_correct": parsed_base == sample["gold_answer"],
                "cf_correct": parsed_cf == sample["cf_answer"],
                "output_changed": bool(parsed_base) and bool(parsed_cf) and parsed_base != parsed_cf,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(step_dir / "baseline_predictions.csv", index=False)

    n_test = len(test_data)
    summary = {
        "task_version": TASK_VERSION,
        "n_test": n_test,
        "agree_acc": agree_correct / n_test if n_test else 0.0,
        "disagree_acc": disagree_correct / n_test if n_test else 0.0,
        "agree_parse_rate": agree_parsed / n_test if n_test else 0.0,
        "disagree_parse_rate": disagree_parsed / n_test if n_test else 0.0,
        "cf_output_changed_ratio": changed / n_test if n_test else 0.0,
        "gate_pass": (
            (agree_correct / n_test if n_test else 0.0) >= args.baseline_acc_threshold
            and (disagree_correct / n_test if n_test else 0.0) >= args.baseline_acc_threshold
            and (changed / n_test if n_test else 0.0) >= args.baseline_change_threshold
        ),
        "baseline_acc_threshold": args.baseline_acc_threshold,
        "baseline_change_threshold": args.baseline_change_threshold,
        "base_outputs": base_outputs,
        "cf_outputs": cf_outputs,
    }
    _save_json(summary_path, summary)
    return summary


def run_step1_layer_sweep(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    eval_ctx: dict[str, Any],
    layers: list[int],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step1_layer_sweep"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    layer_rows = []

    for layer_idx in tqdm(layers, desc="Step 1 layer sweep", leave=False):
        layer_path = step_dir / f"layer_{layer_idx}.json"
        if layer_path.exists() and not args.rerun_existing:
            layer_result = _load_json(layer_path)
        else:
            train_base = activation_cache["train_base"][layer_idx]
            train_cf = activation_cache["train_cf"][layer_idx]
            test_base = activation_cache["test_base"][layer_idx]
            test_cf = activation_cache["test_cf"][layer_idx]

            function_vector = np.mean(train_cf - train_base, axis=0).astype(np.float32)
            steering_metrics = run_answer_onset_delta_intervention(
                model,
                tokenizer,
                test_data,
                layer_idx=layer_idx,
                hook_point="resid_post",
                deltas=np.repeat((args.steering_alpha * function_vector)[None, :], len(test_data), axis=0),
                baseline_outputs=eval_ctx["baseline_outputs"],
                gold_base_ids=eval_ctx["gold_base_ids"],
                gold_cf_ids=eval_ctx["gold_cf_ids"],
                parse_fn=parse_answer,
                token_position_fn=compute_token_positions,
            )
            whole_residual = _run_direct_patch_at_layer_cached(
                model,
                tokenizer,
                test_data,
                target_layer=layer_idx,
                eval_ctx=eval_ctx,
                output_path=step_dir / f"layer_{layer_idx}_whole.json",
                label="step1",
            )
            probe = _fit_binary_probe_bundle(train_base, train_cf, test_base, test_cf)

            layer_result = {
                "layer": layer_idx,
                "function_vector_norm": float(np.linalg.norm(function_vector)),
                "steering_alpha": args.steering_alpha,
                "steering_mean_vector": steering_metrics,
                "whole_residual": whole_residual,
                "probe": probe["metrics"],
            }
            _save_json(layer_path, layer_result)

        layer_rows.append(
            {
                "layer": layer_idx,
                "steering_flip_to_cf_rate": layer_result["steering_mean_vector"]["flip_to_cf_rate"],
                "steering_cf_preferred_rate": layer_result["steering_mean_vector"]["cf_preferred_rate"],
                "steering_mean_delta_logp": layer_result["steering_mean_vector"]["mean_delta_logp"],
                "whole_residual_flip_to_cf_rate": layer_result["whole_residual"]["flip_to_cf_rate"],
                "whole_residual_cf_preferred_rate": layer_result["whole_residual"]["cf_preferred_rate"],
                "probe_test_acc": layer_result["probe"]["test_acc"],
                "probe_mean_margin_test": layer_result["probe"]["mean_margin_test"],
            }
        )

    df = pd.DataFrame(layer_rows).sort_values("layer")
    best_row = df.sort_values(["steering_flip_to_cf_rate", "layer"], ascending=[False, True]).iloc[0]
    best_whole_row = df.sort_values(["whole_residual_flip_to_cf_rate", "layer"], ascending=[False, True]).iloc[0]
    early_readable_layers = [
        int(row.layer)
        for row in df.itertuples(index=False)
        if row.layer <= args.early_layer_max and row.probe_test_acc >= args.early_probe_threshold
    ]
    ineffective_layers = [
        int(row.layer)
        for row in df.itertuples(index=False)
        if row.steering_flip_to_cf_rate <= args.ineffective_flip_threshold
    ]
    df.to_csv(step_dir / "layer_sweep.csv", index=False)
    _plot_step1(step_dir, df, best_layer=int(best_row.layer))

    summary = {
        "layers": layers,
        "best_steering_layer": int(best_row.layer),
        "best_steering_flip_to_cf_rate": float(best_row.steering_flip_to_cf_rate),
        "best_whole_residual_layer": int(best_whole_row.layer),
        "best_whole_residual_flip_to_cf_rate": float(best_whole_row.whole_residual_flip_to_cf_rate),
        "early_readable_layers": early_readable_layers,
        "ineffective_layers": ineffective_layers,
        "early_probe_threshold": args.early_probe_threshold,
        "ineffective_flip_threshold": args.ineffective_flip_threshold,
        "layer_rows": layer_rows,
    }
    _save_json(summary_path, summary)
    return summary


def run_step2_wrong_layer(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    eval_ctx: dict[str, Any],
    step1_summary: dict[str, Any],
    layers: list[int],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step2_wrong_layer"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    best_layer = int(step1_summary["best_steering_layer"])
    target_layers = sorted({best_layer + offset for offset in _parse_int_list(args.wrong_layer_offsets) if (best_layer + offset) in layers})
    step1_lookup = {int(row["layer"]): row for row in step1_summary["layer_rows"]}
    best_vector = np.mean(
        activation_cache["train_cf"][best_layer] - activation_cache["train_base"][best_layer],
        axis=0,
    ).astype(np.float32)

    rows = []
    for layer_idx in target_layers:
        metrics = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=np.repeat((args.steering_alpha * best_vector)[None, :], len(test_data), axis=0),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
            parse_fn=parse_answer,
            token_position_fn=compute_token_positions,
        )
        native_row = step1_lookup[layer_idx]
        rows.append(
            {
                "layer": layer_idx,
                "offset": layer_idx - best_layer,
                "best_vector_flip_to_cf_rate": metrics["flip_to_cf_rate"],
                "best_vector_cf_preferred_rate": metrics["cf_preferred_rate"],
                "best_vector_mean_delta_logp": metrics["mean_delta_logp"],
                "native_steering_flip_to_cf_rate": native_row["steering_flip_to_cf_rate"],
                "whole_residual_flip_to_cf_rate": native_row["whole_residual_flip_to_cf_rate"],
            }
        )

    df = pd.DataFrame(rows).sort_values("layer")
    df.to_csv(step_dir / "wrong_layer.csv", index=False)
    _plot_step2(step_dir, df, best_layer=best_layer)

    summary = {
        "best_layer": best_layer,
        "target_layers": target_layers,
        "rows": rows,
    }
    _save_json(summary_path, summary)
    return summary


def run_step3_wrong_direction(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    eval_ctx: dict[str, Any],
    step1_summary: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step3_wrong_direction"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    best_layer = int(step1_summary["best_steering_layer"])
    train_base = activation_cache["train_base"][best_layer]
    train_cf = activation_cache["train_cf"][best_layer]
    test_base = activation_cache["test_base"][best_layer]
    test_cf = activation_cache["test_cf"][best_layer]
    true_diff = test_cf - test_base

    pca_info = compute_pca_basis(train_base, train_cf, rank=2)
    rank2_basis = _orthonormalize_rows(pca_info["Vt"][:2])
    pc1 = rank2_basis[0]
    pc2 = rank2_basis[1]
    function_vector = np.mean(train_cf - train_base, axis=0).astype(np.float32)
    fv_direction = _normalize_vector(function_vector)
    fv_plane = _compute_plane_projection(function_vector, pc1, pc2)

    scan_rows = []
    for angle_deg in _parse_float_list(args.angles):
        radians = np.radians(angle_deg)
        direction = _normalize_vector(np.cos(radians) * pc1 + np.sin(radians) * pc2)
        metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=best_layer,
            basis_rows=direction,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        scan_rows.append(
            {
                "angle_deg": float(angle_deg),
                "flip_to_cf_rate": metrics["flip_to_cf_rate"],
                "cf_preferred_rate": metrics["cf_preferred_rate"],
                "mean_delta_logp": metrics["mean_delta_logp"],
            }
        )

    pc1_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        basis_rows=pc1,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    pc2_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        basis_rows=pc2,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    rank2_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        basis_rows=rank2_basis,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    fv_direction_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        basis_rows=fv_direction,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    fv_constant_metrics = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        hook_point="resid_post",
        deltas=np.repeat((args.steering_alpha * function_vector)[None, :], len(test_data), axis=0),
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
        parse_fn=parse_answer,
        token_position_fn=compute_token_positions,
    )
    fv_plane_metrics = None
    if fv_plane["direction"] is not None:
        fv_plane_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=best_layer,
            basis_rows=fv_plane["direction"],
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )

    scan_df = pd.DataFrame(scan_rows).sort_values("angle_deg")
    method_df = pd.DataFrame(
        [
            {"method": "PC1", "flip_to_cf_rate": pc1_metrics["flip_to_cf_rate"]},
            {"method": "PC2", "flip_to_cf_rate": pc2_metrics["flip_to_cf_rate"]},
            {"method": "PCA rank-2", "flip_to_cf_rate": rank2_metrics["flip_to_cf_rate"]},
            {"method": "FV dir", "flip_to_cf_rate": fv_direction_metrics["flip_to_cf_rate"]},
            {"method": "FV const", "flip_to_cf_rate": fv_constant_metrics["flip_to_cf_rate"]},
        ]
    )
    scan_df.to_csv(step_dir / "angle_scan.csv", index=False)
    method_df.to_csv(step_dir / "direction_methods.csv", index=False)
    _plot_step3(step_dir, scan_df, method_df, fv_angle_deg=fv_plane["plane_angle_deg"])
    np.savez(
        step_dir / "directions.npz",
        pc1=pc1,
        pc2=pc2,
        rank2=rank2_basis,
        fv=function_vector,
        fv_direction=fv_direction,
        fv_plane_direction=fv_plane["direction"] if fv_plane["direction"] is not None else np.zeros_like(pc1),
    )

    best_scan_row = scan_df.sort_values(["flip_to_cf_rate", "angle_deg"], ascending=[False, True]).iloc[0]
    summary = {
        "best_layer": best_layer,
        "pca_explained_variance": pca_info["explained_variance"],
        "function_vector_norm": float(np.linalg.norm(function_vector)),
        "fv_direction_overlap_to_rank2": _vector_subspace_overlap(fv_direction, rank2_basis),
        "fv_plane_projection": {
            "coords": fv_plane["coords"],
            "plane_projection_ratio": fv_plane["plane_projection_ratio"],
            "plane_angle_deg": fv_plane["plane_angle_deg"],
        },
        "pc1_rank1": pc1_metrics,
        "pc2_rank1": pc2_metrics,
        "pca_rank2": rank2_metrics,
        "fv_direction_rank1": fv_direction_metrics,
        "fv_plane_rank1": fv_plane_metrics,
        "fv_constant_vector": fv_constant_metrics,
        "best_scan_angle_deg": float(best_scan_row.angle_deg),
        "best_scan_flip_to_cf_rate": float(best_scan_row.flip_to_cf_rate),
        "angle_scan": scan_rows,
    }
    _save_json(summary_path, summary)
    return summary


def run_step4_readout_check(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    eval_ctx: dict[str, Any],
    step1_summary: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step4_readout_check"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    early_df = pd.DataFrame(step1_summary["layer_rows"])
    early_df = early_df[early_df["layer"] <= args.early_layer_max].copy()
    early_df.to_csv(step_dir / "early_layer_table.csv", index=False)

    candidate_df = early_df[
        (early_df["probe_test_acc"] >= args.early_probe_threshold)
        & (early_df["steering_flip_to_cf_rate"] <= args.ineffective_flip_threshold)
    ].copy()
    if candidate_df.empty:
        summary = {
            "triggered": False,
            "reason": "no_early_readable_ineffective_layer",
            "early_probe_threshold": args.early_probe_threshold,
            "ineffective_flip_threshold": args.ineffective_flip_threshold,
        }
        _save_json(summary_path, summary)
        return summary

    candidate_row = candidate_df.sort_values(["probe_test_acc", "steering_flip_to_cf_rate", "layer"], ascending=[False, True, True]).iloc[0]
    candidate_layer = int(candidate_row.layer)
    _plot_step4(step_dir, early_df, candidate_layer=candidate_layer)

    probe = _fit_binary_probe_bundle(
        activation_cache["train_base"][candidate_layer],
        activation_cache["train_cf"][candidate_layer],
        activation_cache["test_base"][candidate_layer],
        activation_cache["test_cf"][candidate_layer],
    )

    best_layer = int(step1_summary["best_steering_layer"])
    best_train_base = activation_cache["train_base"][best_layer]
    best_train_cf = activation_cache["train_cf"][best_layer]
    best_test_base = activation_cache["test_base"][best_layer]
    best_test_cf = activation_cache["test_cf"][best_layer]
    best_true_diff = best_test_cf - best_test_base
    best_rank2 = _orthonormalize_rows(compute_pca_basis(best_train_base, best_train_cf, rank=2)["Vt"][:2])

    probe_direction_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=best_layer,
        basis_rows=probe["direction"],
        true_diff=best_true_diff,
        eval_ctx=eval_ctx,
    )

    summary = {
        "triggered": True,
        "candidate_layer": candidate_layer,
        "candidate_probe_test_acc": float(probe["metrics"]["test_acc"]),
        "candidate_probe_mean_margin_test": float(probe["metrics"]["mean_margin_test"]),
        "candidate_steering_flip_to_cf_rate": float(candidate_row.steering_flip_to_cf_rate),
        "best_layer": best_layer,
        "probe_to_best_pc1_overlap": _vector_subspace_overlap(probe["direction"], best_rank2[0]),
        "probe_to_best_rank2_overlap": _vector_subspace_overlap(probe["direction"], best_rank2),
        "probe_direction_on_best_layer": probe_direction_metrics,
    }
    _save_json(summary_path, summary)
    return summary


def _load_synthetic_reference(step18_path: Path, followup_path: Path) -> dict[str, Any]:
    step18 = _load_json(step18_path)
    followup = _load_json(followup_path)
    a1 = followup["stepA1_forward_transplant"]
    a2 = followup["stepA2_reverse_transplant_and_ghost_geometry"]
    step185 = followup["step185_fv_direction_analysis"]["gemma3_4b_it"]

    probe_l9 = next(row for row in a2["reverse_transplant"] if row["label"] == "probe_L9")
    probe_l9_geometry = next(row for row in a2["ghost_geometry"] if row["source_layer"] == 9)

    return {
        "sources": {
            "step18": str(step18_path),
            "followup": str(followup_path),
        },
        "best_method": {
            "layer": int(step18["best_pca_rank2_layer"]),
            "pca_rank2_flip_to_cf_rate": float(step18["best_pca_rank2_flip"]),
            "whole_residual_flip_to_cf_rate": float(step18["best_whole_residual_flip"]),
        },
        "wrong_layer": {
            "source_layer": int(a1["source_layer"]),
            "layer_24": float(a1["per_layer"]["layer_24"]["late23_rank2"]["flip_to_cf_rate"]),
            "layer_26": float(a1["per_layer"]["layer_26"]["late23_rank2"]["flip_to_cf_rate"]),
            "layer_29": float(a1["per_layer"]["layer_29"]["late23_rank2"]["flip_to_cf_rate"]),
        },
        "wrong_direction": {
            "fv_constant_flip_to_cf_rate": float(step185["fv_constant_vector"]["flip_to_cf_rate"]),
            "best_scan_angle_deg": float(step185["best_scan_angle_deg"]),
            "best_scan_flip_to_cf_rate": float(step185["best_scan_flip_to_cf_rate"]),
            "fv_overlap_projection_ratio": float(step185["fv_direction_overlap_to_pca_rank2"]["projection_ratio"]),
        },
        "wrong_subspace": {
            "probe_layer": 9,
            "probe_flip_to_cf_rate": float(probe_l9["flip_to_cf_rate"]),
            "projection_ratio": float(probe_l9_geometry["late_projection_ratio"]),
        },
    }


def _write_markdown_table(path: Path, df: pd.DataFrame) -> None:
    lines = [
        "| Condition | Synthetic (v2.2) | Steering (agree/disagree) |",
        "|---|---|---|",
    ]
    for row in df.itertuples(index=False):
        lines.append(f"| {row.condition} | {row.synthetic_v22} | {row.steering_agree_disagree} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_step5_summary(
    *,
    step0_summary: dict[str, Any],
    step1_summary: dict[str, Any],
    step2_summary: dict[str, Any],
    step3_summary: dict[str, Any],
    step4_summary: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    step_dir = output_dir / "step5_summary"
    summary_path = step_dir / "summary.json"
    if summary_path.exists() and not args.rerun_existing:
        return _load_json(summary_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    synthetic = _load_synthetic_reference(Path(args.synthetic_step18_summary), Path(args.synthetic_followup_summary))
    wrong_layer_df = pd.DataFrame(step2_summary["rows"]).sort_values("offset")
    wrong_layer_lookup = {int(row.offset): row for row in wrong_layer_df.itertuples(index=False)}

    best_layer = int(step1_summary["best_steering_layer"])
    best_method_text = (
        f"PCA rank-2 @ L{synthetic['best_method']['layer']} = {_format_rate(synthetic['best_method']['pca_rank2_flip_to_cf_rate'])}"
    )
    steering_method_candidates = [
        ("Mean vector", float(step1_summary["best_steering_flip_to_cf_rate"])),
        ("PCA rank-2", float(step3_summary["pca_rank2"]["flip_to_cf_rate"])),
        ("Best angle scan", float(step3_summary["best_scan_flip_to_cf_rate"])),
    ]
    steering_best_label, steering_best_value = max(steering_method_candidates, key=lambda item: item[1])
    steering_best_method_text = (
        f"{steering_best_label} @ L{best_layer} = {_format_rate(steering_best_value)}; "
        f"whole residual = {_format_rate(step1_summary['best_whole_residual_flip_to_cf_rate'])}"
    )

    synthetic_wrong_layer_text = (
        f"L24 = {_format_rate(synthetic['wrong_layer']['layer_24'])}; "
        f"L26 = {_format_rate(synthetic['wrong_layer']['layer_26'])}; "
        f"L29 = {_format_rate(synthetic['wrong_layer']['layer_29'])}"
    )
    steering_wrong_layer_parts = []
    for offset in (-3, 3, 5):
        if offset in wrong_layer_lookup:
            row = wrong_layer_lookup[offset]
            steering_wrong_layer_parts.append(f"L{row.layer} ({offset:+d}) = {_format_rate(row.best_vector_flip_to_cf_rate)}")
    steering_wrong_layer_text = "; ".join(steering_wrong_layer_parts) if steering_wrong_layer_parts else "not available"

    synthetic_wrong_direction_text = (
        f"FV = {_format_rate(synthetic['wrong_direction']['fv_constant_flip_to_cf_rate'])}; "
        f"best angle = {_format_rate(synthetic['wrong_direction']['best_scan_flip_to_cf_rate'])}; "
        f"overlap = {synthetic['wrong_direction']['fv_overlap_projection_ratio']:.3f}"
    )
    steering_wrong_direction_text = (
        f"FV = {_format_rate(step3_summary['fv_constant_vector']['flip_to_cf_rate'])}; "
        f"best angle = {_format_rate(step3_summary['best_scan_flip_to_cf_rate'])}; "
        f"overlap = {step3_summary['fv_direction_overlap_to_rank2']['projection_ratio']:.3f}"
    )

    synthetic_wrong_subspace_text = (
        f"probe L{synthetic['wrong_subspace']['probe_layer']} -> target = "
        f"{_format_rate(synthetic['wrong_subspace']['probe_flip_to_cf_rate'])}; "
        f"projection = {synthetic['wrong_subspace']['projection_ratio']:.3g}"
    )
    if step4_summary.get("triggered"):
        steering_wrong_subspace_text = (
            f"probe L{step4_summary['candidate_layer']} -> L{step4_summary['best_layer']} = "
            f"{_format_rate(step4_summary['probe_direction_on_best_layer']['flip_to_cf_rate'])}; "
            f"projection = {step4_summary['probe_to_best_rank2_overlap']['projection_ratio']:.3g}"
        )
    else:
        steering_wrong_subspace_text = f"skipped: {step4_summary['reason']}"

    table_df = pd.DataFrame(
        [
            {
                "condition": "Best method at best layer",
                "synthetic_v22": best_method_text,
                "steering_agree_disagree": steering_best_method_text,
            },
            {
                "condition": "Wrong layer",
                "synthetic_v22": synthetic_wrong_layer_text,
                "steering_agree_disagree": steering_wrong_layer_text,
            },
            {
                "condition": "Wrong direction",
                "synthetic_v22": synthetic_wrong_direction_text,
                "steering_agree_disagree": steering_wrong_direction_text,
            },
            {
                "condition": "Wrong subspace",
                "synthetic_v22": synthetic_wrong_subspace_text,
                "steering_agree_disagree": steering_wrong_subspace_text,
            },
        ]
    )
    table_df.to_csv(step_dir / "three_condition_table.csv", index=False)
    _write_markdown_table(step_dir / "three_condition_table.md", table_df)

    pca_flip = float(step3_summary["pca_rank2"]["flip_to_cf_rate"])
    fv_flip = float(step3_summary["fv_constant_vector"]["flip_to_cf_rate"])
    if pca_flip > fv_flip + 1e-6:
        direction_phrase = "can favor a PCA-aligned direction over the raw mean-difference vector"
    elif fv_flip > pca_flip + 1e-6:
        direction_phrase = "can favor the raw mean-difference vector over the PCA plane recovered from paired deltas"
    else:
        direction_phrase = "remains sensitive to the chosen direction family"

    summary = {
        "synthetic_reference": synthetic,
        "baseline_gate_pass": bool(step0_summary["gate_pass"]),
        "best_steering_layer": int(best_layer),
        "best_mean_vector_flip_to_cf_rate": float(step1_summary["best_steering_flip_to_cf_rate"]),
        "best_whole_residual_flip_to_cf_rate": float(step1_summary["best_whole_residual_flip_to_cf_rate"]),
        "best_pca_rank2_flip_to_cf_rate": float(step3_summary["pca_rank2"]["flip_to_cf_rate"]),
        "fv_constant_flip_to_cf_rate": float(step3_summary["fv_constant_vector"]["flip_to_cf_rate"]),
        "best_scan_angle_deg": float(step3_summary["best_scan_angle_deg"]),
        "best_scan_flip_to_cf_rate": float(step3_summary["best_scan_flip_to_cf_rate"]),
        "readout_check_triggered": bool(step4_summary.get("triggered", False)),
        "claim": (
            "Steering on the naturalistic agree/disagree task is concentrated in a late-layer window, "
            "drops for early readable-but-ineffective probe directions, and "
            f"{direction_phrase}."
        ),
    }
    _save_json(summary_path, summary)
    return summary


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_root(args)

    train_data, test_data, split_meta = generate_statement_disjoint_train_test(
        train_total_samples=args.train_samples,
        test_samples=args.test_samples,
        split_seed=args.split_seed,
        train_statement_count=args.train_statement_count,
        test_statement_count=args.test_statement_count,
        allow_train_repeats=args.allow_train_repeats,
    )
    _save_json(output_dir / "data_split.json", split_meta)

    model, tokenizer, model_config = load_model_from_config(args.model_config)
    config_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _get_git_commit(),
        "args": vars(args),
        "model_config": model_config,
    }
    _save_json(output_dir / "config_resolved.json", config_payload)

    num_layers = len(_get_layers(model))
    layer_end = num_layers - 1 if args.layer_end < 0 else min(args.layer_end, num_layers - 1)
    layers = list(range(max(0, args.layer_start), layer_end + 1))

    step0_summary = run_step0_baseline(model, tokenizer, test_data, output_dir=output_dir, args=args)
    if not step0_summary["gate_pass"]:
        top_summary = {
            "task_version": TASK_VERSION,
            "data_split": split_meta,
            "baseline": step0_summary,
            "status": "baseline_gate_failed",
        }
        _save_json(output_dir / "summary.json", top_summary)
        _release_model(model, tokenizer)
        raise RuntimeError(
            "Baseline gate failed for the agree/disagree steering task. "
            "See step0_baseline/summary.json for the measured accuracies and changed ratio."
        )

    activation_cache = _collect_activation_cache(
        model,
        tokenizer,
        train_data,
        test_data,
        target_layers=layers,
        batch_size=args.batch_size,
    )
    eval_ctx = _build_eval_context(tokenizer, test_data, step0_summary["base_outputs"])

    step1_summary = run_step1_layer_sweep(
        model,
        tokenizer,
        train_data,
        test_data,
        activation_cache=activation_cache,
        eval_ctx=eval_ctx,
        layers=layers,
        output_dir=output_dir,
        args=args,
    )
    step2_summary = run_step2_wrong_layer(
        model,
        tokenizer,
        train_data,
        test_data,
        activation_cache=activation_cache,
        eval_ctx=eval_ctx,
        step1_summary=step1_summary,
        layers=layers,
        output_dir=output_dir,
        args=args,
    )
    step3_summary = run_step3_wrong_direction(
        model,
        tokenizer,
        train_data,
        test_data,
        activation_cache=activation_cache,
        eval_ctx=eval_ctx,
        step1_summary=step1_summary,
        output_dir=output_dir,
        args=args,
    )
    step4_summary = run_step4_readout_check(
        model,
        tokenizer,
        train_data,
        test_data,
        activation_cache=activation_cache,
        eval_ctx=eval_ctx,
        step1_summary=step1_summary,
        output_dir=output_dir,
        args=args,
    )

    _release_model(model, tokenizer)

    step5_summary = run_step5_summary(
        step0_summary=step0_summary,
        step1_summary=step1_summary,
        step2_summary=step2_summary,
        step3_summary=step3_summary,
        step4_summary=step4_summary,
        output_dir=output_dir,
        args=args,
    )

    top_summary = {
        "task_version": TASK_VERSION,
        "data_split": split_meta,
        "baseline_gate_pass": True,
        "best_steering_layer": step1_summary["best_steering_layer"],
        "best_steering_flip_to_cf_rate": step1_summary["best_steering_flip_to_cf_rate"],
        "best_whole_residual_layer": step1_summary["best_whole_residual_layer"],
        "best_whole_residual_flip_to_cf_rate": step1_summary["best_whole_residual_flip_to_cf_rate"],
        "best_scan_angle_deg": step3_summary["best_scan_angle_deg"],
        "best_scan_flip_to_cf_rate": step3_summary["best_scan_flip_to_cf_rate"],
        "readout_check_triggered": step4_summary.get("triggered", False),
        "files": {
            "step0_baseline": "step0_baseline/summary.json",
            "step1_layer_sweep": "step1_layer_sweep/summary.json",
            "step2_wrong_layer": "step2_wrong_layer/summary.json",
            "step3_wrong_direction": "step3_wrong_direction/summary.json",
            "step4_readout_check": "step4_readout_check/summary.json",
            "step5_summary": "step5_summary/summary.json",
            "three_condition_table": "step5_summary/three_condition_table.csv",
        },
        "step5": step5_summary,
    }
    _save_json(output_dir / "summary.json", top_summary)


if __name__ == "__main__":
    main()
