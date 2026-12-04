"""Follow-up diagnostics for late causal geometry and OOD taxonomy.

Sequence:
 18.5. FV direction analysis
 A2+B. Reverse transplant + ghost-readout geometry
 A1. Forward transplant from the late bottleneck
 A_control. L23 attn_out necessity ablation
 OOD. Taxonomy predictive validation
"""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.linalg import subspace_angles
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.datasets.ruleswitch.evaluate import parse_answer
from src.datasets.ruleswitch.generator import (
    PROMPT_VARIANTS,
    canonicalize_template_variant,
    compute_token_positions,
    generate_dataset,
    generate_disjoint_train_test_from_exhaustive,
    generate_exhaustive_dataset,
    stable_sample_key,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    get_valid_output_symbols,
    greedy_decode_until_answer,
    run_answer_onset_delta_intervention,
    run_window_patching_intervention,
)
from src.models.hf_wrapper import _get_hook_module, _get_layers, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.runtime import configure_hf_environment


DEFAULT_STEPS = ["18.5", "A2", "A1", "A_control", "OOD"]
DEFAULT_TASK_VERSION = "v2.2"
DEFAULT_POSITION = "answer_onset"
DEFAULT_STEP185_ANGLES_4B = list(range(0, 181, 15))
DEFAULT_STEP185_ANGLES_12B = [0, 30, 60, 90, 120, 150, 180]
DEFAULT_GHOST_LAYERS_4B = [9, 17, 23]
DEFAULT_FORWARD_TARGET_LAYERS_4B = [17, 20, 22, 24, 26, 29]
DEFAULT_OOD_SURFACES = ["paraphrase", "symbol", "prompt_format", "blank_line"]
DEFAULT_4B_TARGET_LAYER = 23
DEFAULT_12B_TARGET_LAYER = 29
DEFAULT_12B_REDUCED_PROBE_LAYER = 9

SURFACE_EXPECTATIONS = {
    "paraphrase": "portable_subspace",
    "symbol": "basis_mismatch",
    "prompt_format": "mechanism_drift",
    "blank_line": "no_late_signal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run late causal geometry and OOD follow-up diagnostics")
    parser.add_argument("--output-root", default="runs/late_geometry_followups")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--steps", nargs="+", default=DEFAULT_STEPS)
    parser.add_argument("--prompt-variant", default="output")
    parser.add_argument("--template-variant", default="t1_current")
    parser.add_argument("--batch-size-4b", type=int, default=8)
    parser.add_argument("--batch-size-12b", type=int, default=4)
    parser.add_argument("--support-holdout-samples", type=int, default=90)
    parser.add_argument("--support-split-seed", type=int, default=123)
    parser.add_argument("--allow-overlapping-train-test", action="store_true")

    parser.add_argument("--mainline-train-samples-4b", type=int, default=1000)
    parser.add_argument("--mainline-train-samples-12b", type=int, default=1000)
    parser.add_argument("--step185-target-layer-4b", type=int, default=DEFAULT_4B_TARGET_LAYER)
    parser.add_argument("--step185-target-layer-12b", type=int, default=DEFAULT_12B_TARGET_LAYER)
    parser.add_argument("--step185-angles-4b", nargs="+", type=float, default=DEFAULT_STEP185_ANGLES_4B)
    parser.add_argument("--step185-angles-12b", nargs="+", type=float, default=DEFAULT_STEP185_ANGLES_12B)
    parser.add_argument("--step185-fv-alpha", type=float, default=1.0)

    parser.add_argument("--ghost-layers-4b", nargs="+", type=int, default=DEFAULT_GHOST_LAYERS_4B)
    parser.add_argument("--forward-target-layers-4b", nargs="+", type=int, default=DEFAULT_FORWARD_TARGET_LAYERS_4B)
    parser.add_argument("--reduced-probe-layer-12b", type=int, default=DEFAULT_12B_REDUCED_PROBE_LAYER)
    parser.add_argument("--skip-12b-reduced", action="store_true")

    parser.add_argument("--acontrol-window-start-key", default="post_query_input")

    parser.add_argument("--ood-train-samples", type=int, default=1000)
    parser.add_argument("--ood-surfaces", nargs="+", default=DEFAULT_OOD_SURFACES)
    parser.add_argument("--ood-taxonomy-layer-4b", type=int, default=DEFAULT_4B_TARGET_LAYER)
    parser.add_argument("--ood-no-late-threshold", type=float, default=0.01)
    parser.add_argument("--ood-portable-floor", type=float, default=0.15)
    parser.add_argument("--ood-portable-ratio", type=float, default=0.75)
    parser.add_argument("--ood-basis-mismatch-id-floor", type=float, default=0.05)
    parser.add_argument("--ood-basis-mismatch-refit-floor", type=float, default=0.10)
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
    repo_root = Path(__file__).resolve().parents[1]
    git_head = repo_root / ".git"
    if not git_head.exists():
        return "unknown"
    try:
        import subprocess

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_root,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ordered_unique(values: list[Any]) -> list[Any]:
    seen = set()
    ordered = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _refresh_summary_config(summary: dict[str, Any], args: argparse.Namespace) -> None:
    config = summary.setdefault("config", {})
    config["steps"] = _ordered_unique(list(config.get("steps", [])) + list(args.steps))
    config["task_version"] = DEFAULT_TASK_VERSION
    config["prompt_variant"] = args.prompt_variant
    config["template_variant"] = args.template_variant
    config["batch_size_4b"] = args.batch_size_4b
    config["batch_size_12b"] = args.batch_size_12b
    config["support_holdout_samples"] = args.support_holdout_samples
    config["support_split_seed"] = args.support_split_seed
    config["allow_overlapping_train_test"] = args.allow_overlapping_train_test
    config["mainline_train_samples_4b"] = args.mainline_train_samples_4b
    config["mainline_train_samples_12b"] = args.mainline_train_samples_12b
    config["step185_target_layer_4b"] = args.step185_target_layer_4b
    config["step185_target_layer_12b"] = args.step185_target_layer_12b
    config["ghost_layers_4b"] = args.ghost_layers_4b
    config["forward_target_layers_4b"] = args.forward_target_layers_4b
    config["reduced_probe_layer_12b"] = args.reduced_probe_layer_12b
    config["skip_12b_reduced"] = args.skip_12b_reduced
    config["acontrol_window_start_key"] = args.acontrol_window_start_key
    config["ood_surfaces"] = args.ood_surfaces
    config["ood_train_samples"] = args.ood_train_samples
    config["ood_taxonomy_layer_4b"] = args.ood_taxonomy_layer_4b
    config.setdefault("git_commit", _get_git_commit())
    config.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    config["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")


def _write_bundle_summary(output_dir: Path, summary: dict[str, Any], args: argparse.Namespace) -> None:
    _refresh_summary_config(summary, args)
    _save_json(output_dir / "summary.json", summary)


def _copy_sample(sample: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(sample))


def _get_field(sample: dict[str, Any], field_key: str) -> Any:
    value: Any = sample
    for part in field_key.split("."):
        value = value[part]
    return value


def _build_rule1_to_rule2_dataset(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    transformed = []
    for sample in dataset:
        item = _copy_sample(sample)
        item["prompt"] = sample["controls"]["same_rule_prompt"]
        item["gold_answer"] = sample["controls"]["same_rule_answer"]
        item["cf_prompt"] = sample["prompt"]
        item["cf_answer"] = sample["gold_answer"]
        item["source_prompt"] = sample["prompt"]
        item["source_answer"] = sample["gold_answer"]
        item["base_rule_state"] = "rule1"
        item["target_rule_state"] = "rule2"
        transformed.append(item)
    return transformed


def _prepare_surface_pairs(
    *,
    train_samples: int,
    prompt_variant: str,
    template_variant: str,
    holdout_samples: int,
    split_seed: int,
    allow_overlapping_train_test: bool,
    ood_variant: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if allow_overlapping_train_test:
        raw_train = generate_dataset(
            n_samples=train_samples,
            seed=42,
            task_version=DEFAULT_TASK_VERSION,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        raw_test = generate_exhaustive_dataset(
            seed=split_seed,
            task_version=DEFAULT_TASK_VERSION,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )[:holdout_samples]
        train_keys = {stable_sample_key(sample) for sample in raw_train}
        test_keys = {stable_sample_key(sample) for sample in raw_test}
        split_meta = {
            "mode": "overlap_allowed_random_vs_exhaustive",
            "support_size": len(test_keys),
            "test_samples": len(raw_test),
            "train_total_samples": len(raw_train),
            "train_unique_samples": len(train_keys),
            "overlap_unique_samples": len(train_keys & test_keys),
            "split_seed": split_seed,
            "task_version": DEFAULT_TASK_VERSION,
            "ood_variant": ood_variant or "base",
            "prompt_variant": prompt_variant,
            "template_variant": template_variant,
        }
    else:
        raw_train, raw_test, split_meta = generate_disjoint_train_test_from_exhaustive(
            train_total_samples=train_samples,
            test_samples=holdout_samples,
            split_seed=split_seed,
            task_version=DEFAULT_TASK_VERSION,
            ood_variant=ood_variant,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
    train_data = _build_rule1_to_rule2_dataset(raw_train)
    test_data = _build_rule1_to_rule2_dataset(raw_test)
    return raw_train, raw_test, train_data, test_data, split_meta


def _build_eval_context(model, tokenizer, test_data: list[dict[str, Any]], *, batch_size: int) -> dict[str, Any]:
    return {
        "baseline_outputs": generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size),
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
    }


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (true_diff @ basis.T) @ basis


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


def _subspace_overlap(basis_a: np.ndarray, basis_b: np.ndarray, rank: int) -> dict[str, Any]:
    a = _orthonormalize_rows(basis_a[:rank]).T
    b = _orthonormalize_rows(basis_b[:rank]).T
    angles = np.degrees(subspace_angles(a, b))
    cosines = np.cos(np.radians(angles))
    return {
        "rank": rank,
        "principal_angles_deg": angles.tolist(),
        "canonical_cosines": cosines.tolist(),
        "mean_cosine_sq": float(np.mean(cosines ** 2)),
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


def _confidence_stats(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    max_proba = probabilities.max(axis=1)
    true_class_proba = probabilities[np.arange(len(labels)), labels]
    preds = probabilities.argmax(axis=1)
    correct_mask = preds == labels
    return {
        "mean_max_proba": float(np.mean(max_proba)),
        "median_max_proba": float(np.median(max_proba)),
        "p10_max_proba": float(np.quantile(max_proba, 0.10)),
        "p90_max_proba": float(np.quantile(max_proba, 0.90)),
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
    X_train = np.concatenate([train_base, train_cf], axis=0)
    X_test = np.concatenate([test_base, test_cf], axis=0)
    y_train = np.concatenate([np.zeros(len(train_base), dtype=np.int64), np.ones(len(train_cf), dtype=np.int64)])
    y_test = np.concatenate([np.zeros(len(test_base), dtype=np.int64), np.ones(len(test_cf), dtype=np.int64)])

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, solver="lbfgs")),
    ])
    pipeline.fit(X_train, y_train)

    train_proba = pipeline.predict_proba(X_train)
    test_proba = pipeline.predict_proba(X_test)
    train_pred = np.argmax(train_proba, axis=1)
    test_pred = np.argmax(test_proba, axis=1)

    scaler = pipeline.named_steps["scale"]
    clf = pipeline.named_steps["clf"]
    coef_scaled = clf.coef_[0].astype(np.float32)
    scales = getattr(scaler, "scale_", None)
    if scales is None:
        coef_raw = coef_scaled
    else:
        safe_scales = np.where(np.asarray(scales) > 0, scales, 1.0)
        coef_raw = (coef_scaled / safe_scales).astype(np.float32)
    direction = _normalize_vector(coef_raw)
    if float(np.mean(train_cf @ direction) - np.mean(train_base @ direction)) < 0:
        direction = -direction

    return {
        "direction": direction,
        "metrics": {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "chance": 0.5,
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


def _classify_ood_surface(
    *,
    whole_residual_flip: float,
    id_direct_flip: float,
    ood_refit_flip: float,
    args: argparse.Namespace,
) -> str:
    refit_gain = ood_refit_flip - id_direct_flip
    if whole_residual_flip <= args.ood_no_late_threshold and ood_refit_flip <= args.ood_no_late_threshold:
        return "no_late_signal"
    if (
        id_direct_flip >= args.ood_portable_floor
        and ood_refit_flip > 0
        and id_direct_flip >= args.ood_portable_ratio * ood_refit_flip
    ):
        return "portable_subspace"
    if (
        id_direct_flip <= args.ood_basis_mismatch_id_floor
        and refit_gain >= args.ood_basis_mismatch_refit_floor
    ):
        return "basis_mismatch"
    return "mechanism_drift"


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
        raise ValueError(f"Expected right padding_side for token_position alignment, got {tokenizer.padding_side!r}")
    layers = _get_layers(model)
    collected: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in target_layers}

    for start in tqdm(range(0, len(dataset), batch_size), desc=desc, leave=False):
        batch_samples = dataset[start : start + batch_size]
        target_tokens: list[int] = []
        chat_prompts: list[str] = []

        for sample in batch_samples:
            prompt = _get_field(sample, prompt_key)
            token_positions = compute_token_positions(prompt, tokenizer)
            target_token = token_positions.get(DEFAULT_POSITION, -1)
            if target_token < 0:
                raise ValueError(f"Missing token position {DEFAULT_POSITION} for prompt_key={prompt_key}")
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

        for sample_idx, target_token in enumerate(target_tokens):
            sequence_length = int(sequence_lengths[sample_idx])
            if target_token >= sequence_length:
                raise IndexError(f"Token position {target_token} out of range for sample {start + sample_idx}")
            for layer_idx in target_layers:
                hidden = captured[layer_idx][sample_idx]
                if not torch.isfinite(hidden).all():
                    raise ValueError(
                        f"Non-finite activations at layer={layer_idx}. "
                        "Check model dtype; Gemma 3 12B is unstable in float16 on this machine."
                    )
                collected[layer_idx].append(hidden[target_token].numpy())

    return {
        layer_idx: np.asarray(values, dtype=np.float32)
        for layer_idx, values in collected.items()
    }


def _collect_mainline_activation_cache(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layers: list[int],
    batch_size: int,
    tag: str,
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
            desc=f"{tag} train rule1 acts",
            batch_size=batch_size,
        ),
        "train_cf": _collect_layerwise_token_activations(
            model,
            tokenizer,
            train_data,
            layers,
            prompt_key="cf_prompt",
            desc=f"{tag} train rule2 acts",
            batch_size=batch_size,
        ),
        "test_base": _collect_layerwise_token_activations(
            model,
            tokenizer,
            test_data,
            layers,
            prompt_key="prompt",
            desc=f"{tag} test rule1 acts",
            batch_size=batch_size,
        ),
        "test_cf": _collect_layerwise_token_activations(
            model,
            tokenizer,
            test_data,
            layers,
            prompt_key="cf_prompt",
            desc=f"{tag} test rule2 acts",
            batch_size=batch_size,
        ),
        "eval_ctx": _build_eval_context(model, tokenizer, test_data, batch_size=batch_size),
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
        desc=f"{label} cache cf L{target_layer}",
    )
    try:
        metrics = run_window_patching_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            source_sequences=source_sequences,
            source_prompt_key="cf_prompt",
            window_type="answer_onset",
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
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
    )


def _plot_step185(step_dir: Path, tag: str, df: pd.DataFrame, *, fv_angle_deg: float | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(df["angle_deg"], df["flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965")
    if fv_angle_deg is not None:
        axes[0].axvline(fv_angle_deg, color="#C44536", linestyle="--", linewidth=1.5, label="FV plane angle")
        axes[0].legend()
    axes[0].set_title(f"{tag}: rank-1 scan in PC1/PC2 plane")
    axes[0].set_xlabel("angle (deg)")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(df["angle_deg"], df["cf_preferred_rate"], marker="o", linewidth=2, color="#5B8E7D")
    if fv_angle_deg is not None:
        axes[1].axvline(fv_angle_deg, color="#C44536", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"{tag}: cf-preferred scan")
    axes[1].set_xlabel("angle (deg)")
    axes[1].set_ylabel("cf_preferred_rate")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / f"{tag}_angle_scan.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step185_fv_direction_analysis(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    model_name: str,
    target_layer: int,
    scan_angles: list[float],
    fv_alpha: float,
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / f"{model_name}_summary.json"
    if result_path.exists():
        return _load_json(result_path)

    train_base = activation_cache["train_base"][target_layer]
    train_cf = activation_cache["train_cf"][target_layer]
    test_base = activation_cache["test_base"][target_layer]
    test_cf = activation_cache["test_cf"][target_layer]
    eval_ctx = activation_cache["eval_ctx"]
    true_diff = test_cf - test_base

    pca_info = compute_pca_basis(train_base, train_cf, rank=2)
    rank2_basis = _orthonormalize_rows(pca_info["Vt"][:2])
    pc1 = rank2_basis[0]
    pc2 = rank2_basis[1]
    function_vector = np.mean(train_cf - train_base, axis=0).astype(np.float32)
    fv_dir = _normalize_vector(function_vector)
    fv_plane = _compute_plane_projection(function_vector, pc1, pc2)

    scan_rows = []
    for angle_deg in scan_angles:
        radians = np.radians(angle_deg)
        direction = _normalize_vector(np.cos(radians) * pc1 + np.sin(radians) * pc2)
        metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            basis_rows=direction,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        scan_rows.append({
            "angle_deg": float(angle_deg),
            "flip_to_cf_rate": metrics["flip_to_cf_rate"],
            "cf_preferred_rate": metrics["cf_preferred_rate"],
            "mean_delta_logp": metrics["mean_delta_logp"],
        })

    pc1_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        basis_rows=pc1,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    pc2_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        basis_rows=pc2,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    fv_dir_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        basis_rows=fv_dir,
        true_diff=true_diff,
        eval_ctx=eval_ctx,
    )
    fv_constant = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        deltas=np.repeat((fv_alpha * function_vector)[None, :], len(test_data), axis=0),
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
    )

    fv_plane_metrics = None
    if fv_plane["direction"] is not None:
        fv_plane_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            basis_rows=fv_plane["direction"],
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )

    df = pd.DataFrame(scan_rows).sort_values("angle_deg")
    df.to_csv(step_dir / f"{model_name}_angle_scan.csv", index=False)
    _plot_step185(step_dir, model_name, df, fv_angle_deg=fv_plane["plane_angle_deg"])

    np.savez(
        step_dir / f"{model_name}_directions.npz",
        pc1=pc1,
        pc2=pc2,
        fv=function_vector,
        fv_dir=fv_dir,
        fv_plane_dir=fv_plane["direction"] if fv_plane["direction"] is not None else np.zeros_like(pc1),
    )

    best_row = df.loc[df["flip_to_cf_rate"].idxmax()]
    result = {
        "model_name": model_name,
        "target_layer": target_layer,
        "pca_explained_variance": pca_info["explained_variance"],
        "function_vector_norm": float(np.linalg.norm(function_vector)),
        "fv_direction_overlap_to_pca_rank2": _vector_subspace_overlap(fv_dir, rank2_basis),
        "fv_plane_projection": {
            "coords": fv_plane["coords"],
            "plane_projection_ratio": fv_plane["plane_projection_ratio"],
            "plane_angle_deg": fv_plane["plane_angle_deg"],
        },
        "pc1_rank1": pc1_metrics,
        "pc2_rank1": pc2_metrics,
        "fv_direction_rank1": fv_dir_metrics,
        "fv_plane_rank1": fv_plane_metrics,
        "fv_constant_vector": fv_constant,
        "best_scan_angle_deg": float(best_row["angle_deg"]),
        "best_scan_flip_to_cf_rate": float(best_row["flip_to_cf_rate"]),
        "angle_scan": scan_rows,
    }
    _save_json(result_path, result)
    return result


def _plot_a2(step_dir: Path, reverse_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ordered = reverse_df.sort_values("flip_to_cf_rate", ascending=False)
    axes[0].bar(ordered["label"], ordered["flip_to_cf_rate"], color="#1B4965")
    axes[0].set_title("Reverse transplant on L23")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(True, axis="y", alpha=0.25)

    scatter = reverse_df.dropna(subset=["late_projection_ratio"])
    axes[1].scatter(scatter["late_projection_ratio"], scatter["flip_to_cf_rate"], color="#C44536", s=70)
    for row in scatter.itertuples(index=False):
        axes[1].annotate(row.label, (row.late_projection_ratio, row.flip_to_cf_rate), fontsize=8)
    axes[1].set_title("Ghost-readout geometry")
    axes[1].set_xlabel("projection ratio to L23 rank-2")
    axes[1].set_ylabel("flip_to_cf_rate on L23")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / "reverse_transplant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step_a2_reverse_transplant_and_ghost_geometry(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    target_layer: int,
    ghost_layers: list[int],
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    late_train_base = activation_cache["train_base"][target_layer]
    late_train_cf = activation_cache["train_cf"][target_layer]
    late_test_base = activation_cache["test_base"][target_layer]
    late_test_cf = activation_cache["test_cf"][target_layer]
    late_true_diff = late_test_cf - late_test_base
    eval_ctx = activation_cache["eval_ctx"]

    late_pca = compute_pca_basis(late_train_base, late_train_cf, rank=2)
    late_rank2 = _orthonormalize_rows(late_pca["Vt"][:2])
    late_pc1 = late_rank2[0]
    late_pc2 = late_rank2[1]
    late_fv_dir = _normalize_vector(np.mean(late_train_cf - late_train_base, axis=0).astype(np.float32))

    geometry_rows = []
    reverse_rows = []
    direction_artifacts: dict[str, np.ndarray] = {
        "L23_PC1": late_pc1,
        "L23_PC2": late_pc2,
        "L23_rank2": late_rank2,
        "L23_FV_dir": late_fv_dir,
    }

    for layer_idx in ghost_layers:
        train_base = activation_cache["train_base"][layer_idx]
        train_cf = activation_cache["train_cf"][layer_idx]
        test_base = activation_cache["test_base"][layer_idx]
        test_cf = activation_cache["test_cf"][layer_idx]
        probe = _fit_binary_probe_bundle(train_base, train_cf, test_base, test_cf)
        probe_direction = probe["direction"]
        native_pca = compute_pca_basis(train_base, train_cf, rank=2)
        native_rank2 = _orthonormalize_rows(native_pca["Vt"][:2])
        late_overlap = _vector_subspace_overlap(probe_direction, late_rank2)
        native_overlap = _vector_subspace_overlap(probe_direction, native_rank2)

        direction_artifacts[f"probe_L{layer_idx}"] = probe_direction
        geometry_rows.append({
            "source_layer": layer_idx,
            "probe_test_acc": probe["metrics"]["test_acc"],
            "probe_mean_margin_test": probe["metrics"]["mean_margin_test"],
            "native_projection_ratio": native_overlap["projection_ratio"],
            "native_cosine_to_rank2": native_overlap["cosine_to_subspace"],
            "late_projection_ratio": late_overlap["projection_ratio"],
            "late_cosine_to_l23_rank2": late_overlap["cosine_to_subspace"],
            "late_principal_angle_deg": late_overlap["principal_angle_deg"],
        })

        reverse_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            basis_rows=probe_direction,
            true_diff=late_true_diff,
            eval_ctx=eval_ctx,
        )
        reverse_rows.append({
            "label": f"probe_L{layer_idx}",
            "source_layer": layer_idx,
            "late_projection_ratio": late_overlap["projection_ratio"],
            "flip_to_cf_rate": reverse_metrics["flip_to_cf_rate"],
            "cf_preferred_rate": reverse_metrics["cf_preferred_rate"],
            "mean_delta_logp": reverse_metrics["mean_delta_logp"],
            "probe_test_acc": probe["metrics"]["test_acc"],
        })

    comparator_specs = [
        ("L23_PC1", late_pc1),
        ("L23_PC2", late_pc2),
        ("L23_rank2", late_rank2),
        ("L23_FV_dir", late_fv_dir),
    ]
    for label, direction in comparator_specs:
        metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            basis_rows=direction,
            true_diff=late_true_diff,
            eval_ctx=eval_ctx,
        )
        overlap = _vector_subspace_overlap(direction[0] if direction.ndim == 2 else direction, late_rank2)
        reverse_rows.append({
            "label": label,
            "source_layer": target_layer,
            "late_projection_ratio": overlap["projection_ratio"],
            "flip_to_cf_rate": metrics["flip_to_cf_rate"],
            "cf_preferred_rate": metrics["cf_preferred_rate"],
            "mean_delta_logp": metrics["mean_delta_logp"],
            "probe_test_acc": np.nan,
        })

    whole_residual = _run_direct_patch_at_layer_cached(
        model,
        tokenizer,
        test_data,
        target_layer=target_layer,
        eval_ctx=eval_ctx,
        output_path=step_dir / f"layer_{target_layer}_whole.json",
        label="A2 whole residual",
    )
    reverse_rows.append({
        "label": "whole_residual",
        "source_layer": target_layer,
        "late_projection_ratio": 1.0,
        "flip_to_cf_rate": whole_residual["flip_to_cf_rate"],
        "cf_preferred_rate": whole_residual["cf_preferred_rate"],
        "mean_delta_logp": whole_residual["mean_delta_logp"],
        "probe_test_acc": np.nan,
    })

    geometry_df = pd.DataFrame(geometry_rows).sort_values("source_layer")
    reverse_df = pd.DataFrame(reverse_rows)
    geometry_df.to_csv(step_dir / "ghost_geometry.csv", index=False)
    reverse_df.to_csv(step_dir / "reverse_transplant.csv", index=False)
    _plot_a2(step_dir, reverse_df)
    np.savez(step_dir / "direction_artifacts.npz", **direction_artifacts)

    ghost_layers_detected = [
        int(row.source_layer)
        for row in geometry_df.itertuples(index=False)
        if row.probe_test_acc >= 0.95 and row.late_projection_ratio <= 0.1
    ]
    result = {
        "target_layer": target_layer,
        "ghost_geometry": geometry_rows,
        "reverse_transplant": reverse_rows,
        "ghost_layers": ghost_layers_detected,
        "whole_residual": whole_residual,
    }
    _save_json(result_path, result)
    return result


def run_step_a2_reduced_12b(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    probe_layer: int,
    target_layer: int,
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    probe = _fit_binary_probe_bundle(
        activation_cache["train_base"][probe_layer],
        activation_cache["train_cf"][probe_layer],
        activation_cache["test_base"][probe_layer],
        activation_cache["test_cf"][probe_layer],
    )
    late_train_base = activation_cache["train_base"][target_layer]
    late_train_cf = activation_cache["train_cf"][target_layer]
    late_test_base = activation_cache["test_base"][target_layer]
    late_test_cf = activation_cache["test_cf"][target_layer]
    late_true_diff = late_test_cf - late_test_base
    eval_ctx = activation_cache["eval_ctx"]
    late_pca = compute_pca_basis(late_train_base, late_train_cf, rank=2)
    late_rank2 = _orthonormalize_rows(late_pca["Vt"][:2])
    late_pc1 = late_rank2[0]

    w9_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        basis_rows=probe["direction"],
        true_diff=late_true_diff,
        eval_ctx=eval_ctx,
    )
    pc1_metrics = _run_projected_basis_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        basis_rows=late_pc1,
        true_diff=late_true_diff,
        eval_ctx=eval_ctx,
    )

    result = {
        "probe_layer": probe_layer,
        "target_layer": target_layer,
        "probe_test_acc": probe["metrics"]["test_acc"],
        "probe_to_late_rank2_overlap": _vector_subspace_overlap(probe["direction"], late_rank2),
        "probe_direction_on_target": w9_metrics,
        "late_pc1_on_target": pc1_metrics,
    }
    _save_json(result_path, result)
    return result


def _plot_a1(step_dir: Path, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(df["layer"], df["whole_residual_flip"], marker="o", linewidth=2, color="#1B4965", label="Whole residual")
    axes[0].plot(df["layer"], df["native_rank2_flip"], marker="o", linewidth=2, color="#5B8E7D", label="Native rank-2")
    axes[0].plot(df["layer"], df["late23_rank2_flip"], marker="o", linewidth=2, color="#C44536", label="L23 rank-2 transplant")
    axes[0].plot(df["layer"], df["late23_pc1_flip"], marker="o", linewidth=1.5, linestyle="--", color="#A23B72", label="L23 PC1")
    axes[0].plot(df["layer"], df["late23_pc2_flip"], marker="o", linewidth=1.5, linestyle=":", color="#6C757D", label="L23 PC2")
    axes[0].set_title("Forward transplant curves")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(df["layer"], df["late23_vs_native_rank2_overlap"], marker="o", linewidth=2, color="#1B4965")
    axes[1].set_title("L23 rank-2 overlap with native rank-2")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("mean cosine sq")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / "forward_transplant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step_a1_forward_transplant(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    activation_cache: dict[str, Any],
    source_layer: int,
    target_layers: list[int],
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    source_train_base = activation_cache["train_base"][source_layer]
    source_train_cf = activation_cache["train_cf"][source_layer]
    source_pca = compute_pca_basis(source_train_base, source_train_cf, rank=2)
    late_rank2 = _orthonormalize_rows(source_pca["Vt"][:2])
    late_pc1 = late_rank2[0]
    late_pc2 = late_rank2[1]
    eval_ctx = activation_cache["eval_ctx"]

    rows = []
    per_layer: dict[str, Any] = {}
    for layer_idx in tqdm(target_layers, desc="A1 forward transplant", leave=False):
        train_base = activation_cache["train_base"][layer_idx]
        train_cf = activation_cache["train_cf"][layer_idx]
        test_base = activation_cache["test_base"][layer_idx]
        test_cf = activation_cache["test_cf"][layer_idx]
        true_diff = test_cf - test_base
        native_pca = compute_pca_basis(train_base, train_cf, rank=2)
        native_rank2 = _orthonormalize_rows(native_pca["Vt"][:2])

        whole_residual = _run_direct_patch_at_layer_cached(
            model,
            tokenizer,
            test_data,
            target_layer=layer_idx,
            eval_ctx=eval_ctx,
            output_path=step_dir / f"layer_{layer_idx}_whole.json",
            label="A1 whole residual",
        )
        native_rank2_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            basis_rows=native_rank2,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        late_rank2_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            basis_rows=late_rank2,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        late_pc1_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            basis_rows=late_pc1,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        late_pc2_metrics = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            basis_rows=late_pc2,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        overlap = _subspace_overlap(late_rank2, native_rank2, rank=2)
        row = {
            "layer": layer_idx,
            "whole_residual_flip": whole_residual["flip_to_cf_rate"],
            "native_rank2_flip": native_rank2_metrics["flip_to_cf_rate"],
            "late23_rank2_flip": late_rank2_metrics["flip_to_cf_rate"],
            "late23_pc1_flip": late_pc1_metrics["flip_to_cf_rate"],
            "late23_pc2_flip": late_pc2_metrics["flip_to_cf_rate"],
            "late23_vs_native_rank2_overlap": overlap["mean_cosine_sq"],
        }
        per_layer[f"layer_{layer_idx}"] = {
            "whole_residual": whole_residual,
            "native_rank2": native_rank2_metrics,
            "late23_rank2": late_rank2_metrics,
            "late23_pc1": late_pc1_metrics,
            "late23_pc2": late_pc2_metrics,
            "late23_vs_native_rank2_overlap": overlap,
        }
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("layer")
    df.to_csv(step_dir / "forward_transplant.csv", index=False)
    _plot_a1(step_dir, df)

    result = {
        "source_layer": source_layer,
        "target_layers": target_layers,
        "per_layer": per_layer,
        "earliest_late23_rank2_nonzero_layer": next(
            (int(row.layer) for row in df.itertuples(index=False) if row.late23_rank2_flip > 0.05),
            None,
        ),
    }
    _save_json(result_path, result)
    return result


def _score_outputs(
    dataset: list[dict[str, Any]],
    outputs: list[str],
    *,
    prompt_key: str,
    answer_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    failure_counts: dict[str, int] = {}
    correct = 0
    for sample, output in zip(dataset, outputs):
        valid_symbols = set(sample["valid_output_symbols"])
        parsed = parse_answer(output, valid_symbols=valid_symbols)
        expected = _get_field(sample, answer_key)
        if parsed == expected:
            failure_mode = "correct"
            correct += 1
        elif parsed is None:
            failure_mode = "invalid"
        elif prompt_key == "prompt" and parsed == sample["controls"]["same_rule_answer"]:
            failure_mode = "fallback_to_rule1"
        elif prompt_key == "controls.same_rule_prompt" and parsed == sample["gold_answer"]:
            failure_mode = "spurious_rule2"
        else:
            failure_mode = "other_valid"
        failure_counts[failure_mode] = failure_counts.get(failure_mode, 0) + 1
        records.append({
            "pair_id": sample["pair_id"],
            "prompt_key": prompt_key,
            "expected": expected,
            "parsed": parsed,
            "failure_mode": failure_mode,
        })

    n_total = len(outputs)
    summary = {
        "accuracy": correct / n_total if n_total else 0.0,
        "n_total": n_total,
        "failure_mode_counts": failure_counts,
        "failure_mode_rates": {
            key: value / n_total if n_total else 0.0
            for key, value in failure_counts.items()
        },
        "dominant_failure_mode": max(
            (key for key in failure_counts if key != "correct"),
            key=lambda key: failure_counts[key],
            default="correct",
        ),
    }
    return records, summary


def _evaluate_zero_ablation_prompt_set(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    prompt_key: str,
    answer_key: str,
    layer_idx: int,
    hook_point: str,
    window_start_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    target_module = _get_hook_module(model, layer_idx, hook_point)
    missing_records = []
    outputs = []

    for sample in tqdm(dataset, desc=f"A_control {prompt_key} L{layer_idx}_{hook_point}", leave=False):
        prompt = _get_field(sample, prompt_key)
        token_positions = compute_token_positions(prompt, tokenizer)
        start_pos = token_positions.get(window_start_key, -1)
        if start_pos < 0:
            outputs.append("")
            missing_records.append({
                "pair_id": sample["pair_id"],
                "prompt_key": prompt_key,
                "expected": _get_field(sample, answer_key),
                "parsed": None,
                "failure_mode": "missing_window_start",
            })
            continue

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            hidden_new[0, start_pos:seq_len] = 0.0
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = get_valid_output_symbols(sample)
        handle = target_module.register_forward_hook(_hook)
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
        outputs.append(text)

    scored_records, summary = _score_outputs(dataset, outputs, prompt_key=prompt_key, answer_key=answer_key)
    return scored_records + missing_records, summary


def _plot_acontrol(step_dir: Path, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    pivot_acc = df.pivot(index="candidate", columns="prompt_mode", values="accuracy")
    pivot_acc.plot(kind="bar", ax=axes[0], color=["#1B4965", "#C44536"])
    axes[0].set_title("Accuracy under zero ablation")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(title="prompt mode")

    fallback_rows = []
    for row in df.itertuples(index=False):
        rate_key = "fallback_to_rule1" if row.prompt_mode == "switch" else "spurious_rule2"
        failure_rates = row.failure_mode_rates
        fallback_rows.append({
            "candidate": row.candidate,
            "prompt_mode": row.prompt_mode,
            "targeted_failure_rate": failure_rates.get(rate_key, 0.0),
        })
    fallback_df = pd.DataFrame(fallback_rows)
    fallback_df.pivot(index="candidate", columns="prompt_mode", values="targeted_failure_rate").plot(
        kind="bar", ax=axes[1], color=["#5B8E7D", "#A23B72"]
    )
    axes[1].set_title("Targeted failure mode rate")
    axes[1].set_ylabel("rate")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(title="prompt mode")

    plt.tight_layout()
    fig.savefig(step_dir / "ablation_accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step_acontrol_writer_ablation(
    model,
    tokenizer,
    raw_test_data: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    baseline_switch_outputs = generate_baseline_outputs(model, tokenizer, raw_test_data, prompt_key="prompt", batch_size=args.batch_size_4b)
    baseline_noswitch_outputs = generate_baseline_outputs(
        model,
        tokenizer,
        raw_test_data,
        prompt_key="controls.same_rule_prompt",
        batch_size=args.batch_size_4b,
    )
    _, baseline_switch = _score_outputs(raw_test_data, baseline_switch_outputs, prompt_key="prompt", answer_key="gold_answer")
    _, baseline_noswitch = _score_outputs(
        raw_test_data,
        baseline_noswitch_outputs,
        prompt_key="controls.same_rule_prompt",
        answer_key="controls.same_rule_answer",
    )

    candidates = [
        ("L23_attn_out", 23, "attn_out"),
        ("L23_mlp_out", 23, "mlp_out"),
        ("L22_attn_out", 22, "attn_out"),
    ]
    rows = [
        {
            "candidate": "baseline",
            "prompt_mode": "switch",
            **baseline_switch,
        },
        {
            "candidate": "baseline",
            "prompt_mode": "no_switch",
            **baseline_noswitch,
        },
    ]
    details: dict[str, Any] = {
        "baseline": {
            "switch": baseline_switch,
            "no_switch": baseline_noswitch,
        }
    }

    for label, layer_idx, hook_point in candidates:
        switch_records, switch_summary = _evaluate_zero_ablation_prompt_set(
            model,
            tokenizer,
            raw_test_data,
            prompt_key="prompt",
            answer_key="gold_answer",
            layer_idx=layer_idx,
            hook_point=hook_point,
            window_start_key=args.acontrol_window_start_key,
        )
        noswitch_records, noswitch_summary = _evaluate_zero_ablation_prompt_set(
            model,
            tokenizer,
            raw_test_data,
            prompt_key="controls.same_rule_prompt",
            answer_key="controls.same_rule_answer",
            layer_idx=layer_idx,
            hook_point=hook_point,
            window_start_key=args.acontrol_window_start_key,
        )
        details[label] = {
            "switch": switch_summary,
            "no_switch": noswitch_summary,
            "switch_records": switch_records,
            "no_switch_records": noswitch_records,
        }
        rows.append({"candidate": label, "prompt_mode": "switch", **switch_summary})
        rows.append({"candidate": label, "prompt_mode": "no_switch", **noswitch_summary})

    df = pd.DataFrame(rows)
    df.to_csv(step_dir / "ablation_summary.csv", index=False)
    _plot_acontrol(step_dir, df)

    best_switch_drop = max(
        (
            {
                "candidate": row.candidate,
                "accuracy_drop_vs_baseline": baseline_switch["accuracy"] - row.accuracy,
                "dominant_failure_mode": row.dominant_failure_mode,
            }
            for row in df.itertuples(index=False)
            if row.candidate != "baseline" and row.prompt_mode == "switch"
        ),
        key=lambda item: item["accuracy_drop_vs_baseline"],
    )
    result = {
        "window_start_key": args.acontrol_window_start_key,
        "rows": rows,
        "details": details,
        "most_necessary_candidate_on_switch": best_switch_drop,
    }
    _save_json(result_path, result)
    return result


def _parse_surface_spec(surface_name: str) -> dict[str, Any]:
    if surface_name in PROMPT_VARIANTS:
        return {
            "surface": surface_name,
            "ood_variant": None,
            "prompt_variant": surface_name,
        }
    return {
        "surface": surface_name,
        "ood_variant": surface_name,
        "prompt_variant": "output",
    }


def _plot_ood(step_dir: Path, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(df))
    width = 0.24
    axes[0].bar(x - width, df["whole_residual_flip"], width=width, color="#1B4965", label="Whole residual")
    axes[0].bar(x, df["id_direct_flip"], width=width, color="#5B8E7D", label="ID rank-2")
    axes[0].bar(x + width, df["ood_refit_flip"], width=width, color="#C44536", label="OOD rank-2")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["surface"], rotation=25, ha="right")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].set_title("OOD taxonomy validation")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar(df["surface"], df["subspace_overlap"], color="#A23B72")
    axes[1].set_title("ID vs OOD rank-2 overlap")
    axes[1].set_ylabel("mean cosine sq")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(step_dir / "ood_taxonomy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step_ood_taxonomy_validation(
    model,
    tokenizer,
    *,
    args: argparse.Namespace,
    id_rank2_basis: np.ndarray,
    step_dir: Path,
) -> dict[str, Any]:
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    rows = []
    details: dict[str, Any] = {}
    for surface_name in args.ood_surfaces:
        spec = _parse_surface_spec(surface_name)
        surface_dir = step_dir / surface_name
        surface_dir.mkdir(parents=True, exist_ok=True)
        raw_train, raw_test, train_data, test_data, split_meta = _prepare_surface_pairs(
            train_samples=args.ood_train_samples,
            prompt_variant=spec["prompt_variant"],
            template_variant=args.template_variant,
            holdout_samples=args.support_holdout_samples,
            split_seed=args.support_split_seed,
            allow_overlapping_train_test=args.allow_overlapping_train_test,
            ood_variant=spec["ood_variant"],
        )

        train_base, train_cf = collect_paired_token_activations(
            model,
            tokenizer,
            train_data,
            layer_idx=args.ood_taxonomy_layer_4b,
            hook_point="resid_post",
            desc_prefix=f"OOD {surface_name} train L{args.ood_taxonomy_layer_4b}",
        )
        test_base, test_cf = collect_paired_token_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=args.ood_taxonomy_layer_4b,
            hook_point="resid_post",
            desc_prefix=f"OOD {surface_name} test L{args.ood_taxonomy_layer_4b}",
        )
        true_diff = test_cf - test_base
        eval_ctx = _build_eval_context(model, tokenizer, test_data, batch_size=args.batch_size_4b)
        ood_rank2_basis = _orthonormalize_rows(compute_pca_basis(train_base, train_cf, rank=2)["Vt"][:2])

        whole_residual = _run_direct_patch_at_layer_cached(
            model,
            tokenizer,
            test_data,
            target_layer=args.ood_taxonomy_layer_4b,
            eval_ctx=eval_ctx,
            output_path=surface_dir / "whole_residual.json",
            label=f"OOD {surface_name}",
        )
        id_direct = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=args.ood_taxonomy_layer_4b,
            basis_rows=id_rank2_basis,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        ood_refit = _run_projected_basis_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=args.ood_taxonomy_layer_4b,
            basis_rows=ood_rank2_basis,
            true_diff=true_diff,
            eval_ctx=eval_ctx,
        )
        overlap = _subspace_overlap(id_rank2_basis, ood_rank2_basis, rank=2)
        observed_class = _classify_ood_surface(
            whole_residual_flip=whole_residual["flip_to_cf_rate"],
            id_direct_flip=id_direct["flip_to_cf_rate"],
            ood_refit_flip=ood_refit["flip_to_cf_rate"],
            args=args,
        )
        expected_class = SURFACE_EXPECTATIONS.get(surface_name)

        row = {
            "surface": surface_name,
            "expected_class": expected_class,
            "observed_class": observed_class,
            "prediction_match": None if expected_class is None else bool(expected_class == observed_class),
            "whole_residual_flip": whole_residual["flip_to_cf_rate"],
            "id_direct_flip": id_direct["flip_to_cf_rate"],
            "ood_refit_flip": ood_refit["flip_to_cf_rate"],
            "refit_gain": ood_refit["flip_to_cf_rate"] - id_direct["flip_to_cf_rate"],
            "subspace_overlap": overlap["mean_cosine_sq"],
        }
        rows.append(row)
        details[surface_name] = {
            "surface_spec": spec,
            "split_meta": split_meta,
            "whole_residual": whole_residual,
            "id_direct": id_direct,
            "ood_refit": ood_refit,
            "subspace_overlap": overlap,
        }
        _save_json(surface_dir / "summary.json", details[surface_name])

    df = pd.DataFrame(rows).sort_values("surface")
    df.to_csv(step_dir / "taxonomy_validation.csv", index=False)
    _plot_ood(step_dir, df)
    prediction_match_rate = None
    valid_predictions = [row["prediction_match"] for row in rows if row["prediction_match"] is not None]
    if valid_predictions:
        prediction_match_rate = float(np.mean(valid_predictions))
    result = {
        "rows": rows,
        "details": details,
        "prediction_match_rate": prediction_match_rate,
    }
    _save_json(result_path, result)
    return result


def _build_decision_points(summary: dict[str, Any]) -> dict[str, Any]:
    decisions: dict[str, Any] = {}
    if "step185_fv_direction_analysis" in summary:
        four_b = summary["step185_fv_direction_analysis"].get("gemma3_4b_it", {})
        decisions["fv_direction_analysis"] = {
            "best_scan_angle_deg_4b": four_b.get("best_scan_angle_deg"),
            "best_scan_flip_4b": four_b.get("best_scan_flip_to_cf_rate"),
            "fv_plane_angle_deg_4b": four_b.get("fv_plane_projection", {}).get("plane_angle_deg"),
            "fv_constant_flip_4b": four_b.get("fv_constant_vector", {}).get("flip_to_cf_rate"),
        }
    if "stepA2_reverse_transplant_and_ghost_geometry" in summary:
        a2 = summary["stepA2_reverse_transplant_and_ghost_geometry"]
        decisions["ghost_readout"] = {
            "ghost_layers": a2.get("ghost_layers"),
            "whole_residual_flip": a2.get("whole_residual", {}).get("flip_to_cf_rate"),
        }
    if "stepA1_forward_transplant" in summary:
        decisions["forward_transplant"] = {
            "earliest_late23_rank2_nonzero_layer": summary["stepA1_forward_transplant"].get(
                "earliest_late23_rank2_nonzero_layer"
            )
        }
    if "stepA_control_writer_ablation" in summary:
        decisions["writer_ablation"] = {
            "most_necessary_candidate_on_switch": summary["stepA_control_writer_ablation"].get(
                "most_necessary_candidate_on_switch"
            )
        }
    if "stepOOD_taxonomy_validation" in summary:
        decisions["ood_taxonomy"] = {
            "prediction_match_rate": summary["stepOOD_taxonomy_validation"].get("prediction_match_rate")
        }
    return decisions


def main() -> None:
    configure_hf_environment()
    args = parse_args()
    args.template_variant = canonicalize_template_variant(args.template_variant)
    output_dir = _prepare_output_dir(args)

    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        summary = _load_json(summary_path)
    else:
        summary = {"config": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}}
        _write_bundle_summary(output_dir, summary, args)

    needs_4b = any(step in args.steps for step in ["18.5", "A2", "A1", "A_control", "OOD"])
    if needs_4b:
        model_4b, tokenizer_4b, _ = load_model_from_config("gemma3_4b_it")
        try:
            raw_train_4b, raw_test_4b, train_data_4b, test_data_4b, split_meta_4b = _prepare_surface_pairs(
                train_samples=args.mainline_train_samples_4b,
                prompt_variant=args.prompt_variant,
                template_variant=args.template_variant,
                holdout_samples=args.support_holdout_samples,
                split_seed=args.support_split_seed,
                allow_overlapping_train_test=args.allow_overlapping_train_test,
                ood_variant=None,
            )

            required_layers_4b = set()
            if "18.5" in args.steps:
                required_layers_4b.add(args.step185_target_layer_4b)
            if "A2" in args.steps:
                required_layers_4b.add(args.step185_target_layer_4b)
                required_layers_4b.update(args.ghost_layers_4b)
            if "A1" in args.steps:
                required_layers_4b.add(args.step185_target_layer_4b)
                required_layers_4b.update(args.forward_target_layers_4b)
            if "OOD" in args.steps:
                required_layers_4b.add(args.ood_taxonomy_layer_4b)

            activation_cache_4b = None
            if required_layers_4b:
                activation_cache_4b = _collect_mainline_activation_cache(
                    model_4b,
                    tokenizer_4b,
                    train_data_4b,
                    test_data_4b,
                    target_layers=sorted(required_layers_4b),
                    batch_size=args.batch_size_4b,
                    tag="phase4-followup-4b",
                )

            if "18.5" in args.steps:
                step_dir = output_dir / "step185_fv_direction_analysis"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary["step185_fv_direction_analysis"] = summary.get("step185_fv_direction_analysis", {})
                summary["step185_fv_direction_analysis"]["gemma3_4b_it"] = {
                    "data_split": split_meta_4b,
                    **run_step185_fv_direction_analysis(
                        model_4b,
                        tokenizer_4b,
                        train_data_4b,
                        test_data_4b,
                        activation_cache=activation_cache_4b,
                        model_name="gemma3_4b_it",
                        target_layer=args.step185_target_layer_4b,
                        scan_angles=args.step185_angles_4b,
                        fv_alpha=args.step185_fv_alpha,
                        step_dir=step_dir,
                    ),
                }
                _write_bundle_summary(output_dir, summary, args)

            if "A2" in args.steps:
                step_dir = output_dir / "stepA2_reverse_transplant_and_ghost_geometry"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary["stepA2_reverse_transplant_and_ghost_geometry"] = run_step_a2_reverse_transplant_and_ghost_geometry(
                    model_4b,
                    tokenizer_4b,
                    train_data_4b,
                    test_data_4b,
                    activation_cache=activation_cache_4b,
                    target_layer=args.step185_target_layer_4b,
                    ghost_layers=args.ghost_layers_4b,
                    step_dir=step_dir,
                )
                _write_bundle_summary(output_dir, summary, args)

            if "A1" in args.steps:
                step_dir = output_dir / "stepA1_forward_transplant"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary["stepA1_forward_transplant"] = run_step_a1_forward_transplant(
                    model_4b,
                    tokenizer_4b,
                    train_data_4b,
                    test_data_4b,
                    activation_cache=activation_cache_4b,
                    source_layer=args.step185_target_layer_4b,
                    target_layers=args.forward_target_layers_4b,
                    step_dir=step_dir,
                )
                _write_bundle_summary(output_dir, summary, args)

            if "A_control" in args.steps:
                step_dir = output_dir / "stepA_control_writer_ablation"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary["stepA_control_writer_ablation"] = run_step_acontrol_writer_ablation(
                    model_4b,
                    tokenizer_4b,
                    raw_test_4b,
                    args=args,
                    step_dir=step_dir,
                )
                _write_bundle_summary(output_dir, summary, args)

            if "OOD" in args.steps:
                step_dir = output_dir / "stepOOD_taxonomy_validation"
                step_dir.mkdir(parents=True, exist_ok=True)
                id_rank2_basis = _orthonormalize_rows(
                    compute_pca_basis(
                        activation_cache_4b["train_base"][args.ood_taxonomy_layer_4b],
                        activation_cache_4b["train_cf"][args.ood_taxonomy_layer_4b],
                        rank=2,
                    )["Vt"][:2]
                )
                summary["stepOOD_taxonomy_validation"] = run_step_ood_taxonomy_validation(
                    model_4b,
                    tokenizer_4b,
                    args=args,
                    id_rank2_basis=id_rank2_basis,
                    step_dir=step_dir,
                )
                _write_bundle_summary(output_dir, summary, args)
        finally:
            _release_model(model_4b, tokenizer_4b)

    if ("18.5" in args.steps or "A2" in args.steps) and not args.skip_12b_reduced:
        model_12b, tokenizer_12b, _ = load_model_from_config("gemma3_12b_it")
        try:
            _, _, train_data_12b, test_data_12b, split_meta_12b = _prepare_surface_pairs(
                train_samples=args.mainline_train_samples_12b,
                prompt_variant=args.prompt_variant,
                template_variant=args.template_variant,
                holdout_samples=args.support_holdout_samples,
                split_seed=args.support_split_seed,
                allow_overlapping_train_test=args.allow_overlapping_train_test,
                ood_variant=None,
            )
            activation_cache_12b = _collect_mainline_activation_cache(
                model_12b,
                tokenizer_12b,
                train_data_12b,
                test_data_12b,
                target_layers=[args.reduced_probe_layer_12b, args.step185_target_layer_12b],
                batch_size=args.batch_size_12b,
                tag="phase4-followup-12b",
            )

            if "18.5" in args.steps:
                step_dir = output_dir / "step185_fv_direction_analysis"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary.setdefault("step185_fv_direction_analysis", {})["gemma3_12b_it_reduced"] = {
                    "data_split": split_meta_12b,
                    **run_step185_fv_direction_analysis(
                        model_12b,
                        tokenizer_12b,
                        train_data_12b,
                        test_data_12b,
                        activation_cache=activation_cache_12b,
                        model_name="gemma3_12b_it_reduced",
                        target_layer=args.step185_target_layer_12b,
                        scan_angles=args.step185_angles_12b,
                        fv_alpha=args.step185_fv_alpha,
                        step_dir=step_dir,
                    ),
                }
                _write_bundle_summary(output_dir, summary, args)

            if "A2" in args.steps:
                step_dir = output_dir / "stepA2_reverse_transplant_and_ghost_geometry_12b_reduced"
                step_dir.mkdir(parents=True, exist_ok=True)
                summary["stepA2_reverse_transplant_and_ghost_geometry_12b_reduced"] = {
                    "data_split": split_meta_12b,
                    **run_step_a2_reduced_12b(
                        model_12b,
                        tokenizer_12b,
                        train_data_12b,
                        test_data_12b,
                        activation_cache=activation_cache_12b,
                        probe_layer=args.reduced_probe_layer_12b,
                        target_layer=args.step185_target_layer_12b,
                        step_dir=step_dir,
                    ),
                }
                _write_bundle_summary(output_dir, summary, args)
        finally:
            _release_model(model_12b, tokenizer_12b)

    summary["decision_points"] = _build_decision_points(summary)
    _write_bundle_summary(output_dir, summary, args)
    print(f"Phase 4 follow-up diagnostics complete: {output_dir}")


if __name__ == "__main__":
    main()
