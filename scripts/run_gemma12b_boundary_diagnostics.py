"""Cross-model boundary and Gemma 12B subspace diagnostics.

Sequence:
  7. 12B fine onset sweep at answer_onset
  8. 12B per-PC causal contribution analysis
  9. 12B OOD refit + principal-angle diagnostics
 10. Qwen representation-form quick diagnosis
 11. 12B same-R2 control (adjusted)
 12. 12B writer audit expansion
 13. Probe confidence analysis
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

from src.datasets.ruleswitch.evaluate import parse_answer
from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    generate_dataset,
    generate_exhaustive_dataset,
    generate_ood_dataset,
)
from src.interventions.experiment_utils import (
    cache_sequence_activations,
    collect_paired_token_activations,
    compute_gold_token_ids,
    compute_pca_basis,
    generate_baseline_outputs,
    greedy_decode_until_answer,
    run_answer_onset_delta_intervention,
    run_window_patching_intervention,
)
from src.models.hf_wrapper import _get_hook_module, _get_layers, format_chat_prompt
from src.models.model_configs import load_model_config, load_model_from_config
from src.runtime import configure_hf_environment


DEFAULT_STEPS = ["7", "8", "9", "10", "11", "12", "13"]
DEFAULT_12B_SWEEP_LAYERS = [24, 26, 28, 29, 30, 31, 32]
DEFAULT_12B_PC_COUNT = 7
DEFAULT_OOD_VARIANTS = ["paraphrase", "symbol", "prompt_format"]
DEFAULT_QWEN_PCA_RANKS = [16, 32, 64]
DEFAULT_QWEN_DAS_DIMS = [1, 2, 4, 5]
DEFAULT_POSITION = "answer_onset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gemma 12B boundary and subspace diagnostics")
    parser.add_argument(
        "--output-root",
        default="runs/gemma12b_boundary_diagnostics",
        help="Directory under which a timestamped diagnostics bundle is created.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional exact output directory. If omitted, a timestamped bundle is created under --output-root.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=DEFAULT_STEPS,
        help="Subset of Phase 2 steps to run. Choices: 7 8 9 10 11 12 13",
    )
    parser.add_argument("--task-version", default="v2.2")
    parser.add_argument("--prompt-variant", default="output")
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--probe-train-samples-4b", type=int, default=1000)
    parser.add_argument("--probe-train-samples-cross-model", type=int, default=1000)
    parser.add_argument("--batch-size-4b", type=int, default=8)
    parser.add_argument("--batch-size-cross-model", type=int, default=4)
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument(
        "--twelve-b-sweep-layers",
        nargs="+",
        type=int,
        default=DEFAULT_12B_SWEEP_LAYERS,
    )
    parser.add_argument(
        "--twelve-b-target-layer",
        type=int,
        default=None,
        help="Optional override for the 12B target layer. If unset, step 7 determines it.",
    )
    parser.add_argument("--qwen-target-layer", type=int, default=32)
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


def _build_eval_context(model, tokenizer, test_data: list[dict[str, Any]], *, batch_size: int) -> dict[str, Any]:
    return {
        "baseline_outputs": generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size),
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
    }


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (true_diff @ basis.T) @ basis


def _subspace_overlap(basis_a: np.ndarray, basis_b: np.ndarray, rank: int) -> dict[str, Any]:
    a = basis_a[:rank].T
    b = basis_b[:rank].T
    angles = np.degrees(subspace_angles(a, b))
    cosines = np.cos(np.radians(angles))
    return {
        "rank": rank,
        "principal_angles_deg": angles.tolist(),
        "canonical_cosines": cosines.tolist(),
        "mean_cosine_sq": float(np.mean(cosines ** 2)),
    }


def _resolve_probe_position(token_positions: dict[str, int], position_name: str) -> int:
    if position_name == "switch_block":
        switch = token_positions.get("active_rule_switch", -1)
        query = token_positions.get("post_query_input", -1)
        if switch < 0:
            return -1
        if query > switch:
            return (switch + query) // 2
        return switch
    if position_name == "post_switch_query":
        return token_positions.get("post_query_input", -1)
    if position_name == "answer_onset":
        return token_positions.get("answer_start", -1)
    raise ValueError(f"Unknown probe position: {position_name}")


def _collect_position_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
    *,
    position_name: str,
    desc: str,
    batch_size: int,
) -> dict[int, dict[str, Any]]:
    if getattr(tokenizer, "padding_side", "right") != "right":
        raise ValueError(f"Expected right padding_side for token_position alignment, got {tokenizer.padding_side!r}")
    layers = _get_layers(model)
    collected: dict[int, dict[str, Any]] = {layer_idx: {"X": [], "y": []} for layer_idx in target_layers}

    for start in tqdm(range(0, len(dataset), batch_size), desc=desc, leave=False):
        batch_samples = dataset[start : start + batch_size]
        target_tokens: list[int] = []
        chat_prompts: list[str] = []
        valid_samples: list[dict[str, Any]] = []

        for sample in batch_samples:
            token_positions = compute_token_positions(sample["prompt"], tokenizer)
            target_token = _resolve_probe_position(token_positions, position_name)
            if target_token < 0:
                continue
            target_tokens.append(target_token)
            chat_prompts.append(format_chat_prompt(sample["prompt"], tokenizer))
            valid_samples.append(sample)

        if not valid_samples:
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
            sequence_lengths = [captured[target_layers[0]].shape[1]] * len(valid_samples)

        for sample_idx, sample in enumerate(valid_samples):
            target_token = target_tokens[sample_idx]
            sequence_length = int(sequence_lengths[sample_idx])
            if target_token >= sequence_length:
                continue

            for layer_idx in target_layers:
                hidden = captured[layer_idx][sample_idx]
                collected[layer_idx]["X"].append(hidden[target_token].numpy())
                collected[layer_idx]["y"].append(sample["rule2_id"])

    return collected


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


def _fit_classifier_metrics(
    X_train: np.ndarray,
    y_train: list[str],
    X_test: np.ndarray,
    y_test: list[str],
    *,
    model_type: str,
    random_state: int = 42,
) -> dict[str, Any]:
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    if model_type == "logreg":
        estimator = LogisticRegression(max_iter=3000, solver="lbfgs")
    elif model_type == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(256,),
            activation="relu",
            alpha=1e-4,
            batch_size=64,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported classifier type: {model_type}")

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("clf", estimator),
    ])
    pipeline.fit(X_train, y_train_enc)

    train_proba = pipeline.predict_proba(X_train)
    test_proba = pipeline.predict_proba(X_test)
    train_pred = np.argmax(train_proba, axis=1)
    test_pred = np.argmax(test_proba, axis=1)

    result = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_classes": int(len(encoder.classes_)),
        "chance": float(1.0 / len(encoder.classes_)),
        "train_acc": float(np.mean(train_pred == y_train_enc)),
        "test_acc": float(np.mean(test_pred == y_test_enc)),
        "train_confidence": _confidence_stats(train_proba, y_train_enc),
        "test_confidence": _confidence_stats(test_proba, y_test_enc),
    }
    return result


def _compute_das_directions(
    base_acts: np.ndarray,
    cf_acts: np.ndarray,
    dataset: list[dict[str, Any]],
    n_dims: int,
) -> np.ndarray | None:
    diff = cf_acts - base_acts
    labels = [sample["rule2_id"] for sample in dataset[: len(diff)]]
    n_classes = len(set(labels))
    max_components = min(n_dims, n_classes - 1, diff.shape[1])
    if max_components < 1:
        return None

    lda = LinearDiscriminantAnalysis(n_components=max_components)
    try:
        lda.fit(diff, labels)
        directions = lda.scalings_[:, :max_components].T.astype(np.float32)
        q, _ = np.linalg.qr(directions.T)
        return q.T[:max_components]
    except Exception:
        return None


def _same_r2_pairs(dataset: list[dict[str, Any]]) -> list[tuple[int, int]]:
    groups: dict[str, list[int]] = {}
    for index, sample in enumerate(dataset):
        groups.setdefault(sample["rule2_id"], []).append(index)

    pairs = []
    for index, sample in enumerate(dataset):
        candidates = [candidate for candidate in groups[sample["rule2_id"]] if candidate != index]
        if candidates:
            pairs.append((index, candidates[0]))
    return pairs


def _run_same_r2_control(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
    *,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    result_path = output_dir / "same_r2_control.json"
    if result_path.exists():
        return _load_json(result_path)

    layers = _get_layers(model)
    pairs = _same_r2_pairs(dataset)
    baseline_outputs = generate_baseline_outputs(model, tokenizer, dataset, batch_size=batch_size)
    tok_base = [compute_token_positions(sample["prompt"], tokenizer) for sample in dataset]

    source_indices = sorted({src for _, src in pairs})
    source_acts: dict[int, dict[int, torch.Tensor]] = {}
    for src_idx in tqdm(source_indices, desc="Same-R2 cache", leave=False):
        sample = dataset[src_idx]
        chat_prompt = format_chat_prompt(sample["prompt"], tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer_idx in target_layers:
            def _make_hook(index: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[index] = hidden[0].detach().clone().cpu()

                return _hook

            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for handle in handles:
                handle.remove()
        source_acts[src_idx] = captured

    tok_source = {src_idx: compute_token_positions(dataset[src_idx]["prompt"], tokenizer) for src_idx in source_indices}
    per_layer: dict[str, Any] = {}

    for layer_idx in target_layers:
        n_changed = 0
        n_tested = 0

        for base_idx, src_idx in pairs:
            base_sample = dataset[base_idx]
            base_positions = tok_base[base_idx]
            source_positions = tok_source[src_idx]
            source_hidden = source_acts[src_idx].get(layer_idx)
            if source_hidden is None:
                continue

            base_start = base_positions.get("answer_start", -1)
            source_start = source_positions.get("answer_start", -1)
            if base_start < 0 or source_start < 0:
                continue

            chat_prompt = format_chat_prompt(base_sample["prompt"], tokenizer)
            input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
            seq_len = input_ids.shape[1]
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

            handle = layers[layer_idx].register_forward_hook(_hook)
            try:
                text, _ = greedy_decode_until_answer(model, tokenizer, input_ids, max_new_tokens=8)
            finally:
                handle.remove()

            parsed = parse_answer(text)
            parsed_base = parse_answer(baseline_outputs[base_idx])
            if parsed != parsed_base:
                n_changed += 1
            n_tested += 1

        per_layer[f"layer_{layer_idx}"] = {
            "changed_from_baseline_rate": n_changed / n_tested if n_tested else 0.0,
            "n_changed": n_changed,
            "n_tested": n_tested,
            "layer": layer_idx,
        }

    result = {
        "layers": target_layers,
        "matched_pairs": len(pairs),
        "per_layer": per_layer,
    }
    _save_json(result_path, result)
    return result


def _capture_target_with_candidate_intervention(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    target_layer: int,
    candidate_layer: int,
    candidate_hook_point: str,
    source_sequences: list[torch.Tensor],
    base_positions: list[dict[str, int]],
    cf_positions: list[dict[str, int]],
) -> np.ndarray:
    candidate_module = _get_hook_module(model, candidate_layer, candidate_hook_point)
    target_module = _get_hook_module(model, target_layer, "resid_post")
    captured_acts = []

    for sample_index, sample in enumerate(dataset):
        prompt = sample["cf_prompt"]
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        target_start = cf_positions[sample_index].get("post_query_input", -1)
        answer_pos = cf_positions[sample_index].get("answer_start", -1)
        source_start = base_positions[sample_index].get("post_query_input", -1)
        if min(target_start, answer_pos, source_start) < 0:
            raise ValueError(f"Missing token landmarks for sample {sample_index}")

        captured: dict[str, torch.Tensor] = {}

        def _candidate_hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden_new = hidden.clone()
            source_hidden = source_sequences[sample_index].to(hidden.device, dtype=hidden.dtype)
            window_len = min(hidden.shape[1] - target_start, source_hidden.shape[0] - source_start)
            if window_len > 0:
                hidden_new[0, target_start:target_start + window_len] = source_hidden[
                    source_start:source_start + window_len
                ]
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        def _target_hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["act"] = hidden[0, answer_pos].detach().cpu().float()

        handle_candidate = candidate_module.register_forward_hook(_candidate_hook)
        handle_target = target_module.register_forward_hook(_target_hook)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle_candidate.remove()
            handle_target.remove()

        captured_acts.append(captured["act"].numpy())

    return np.stack(captured_acts, axis=0)


def _compute_rank_erasure(
    base_acts: np.ndarray,
    cf_acts: np.ndarray,
    intervened_acts: np.ndarray,
    basis: np.ndarray,
) -> dict[str, float]:
    base_coords = base_acts @ basis.T
    cf_coords = cf_acts @ basis.T
    intervened_coords = intervened_acts @ basis.T
    cf_norm = np.linalg.norm(cf_coords - base_coords, axis=1) + 1e-10
    intervened_norm = np.linalg.norm(intervened_coords - base_coords, axis=1)
    erasure = 1.0 - (intervened_norm / cf_norm)
    return {
        "mean_rank_erasure": float(np.mean(erasure)),
        "mean_rank_norm_ratio": float(np.mean(intervened_norm / cf_norm)),
    }


def _write_bundle_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    _save_json(output_dir / "summary.json", summary)


def _cross_model_data(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_data = generate_dataset(
        n_samples=args.train_samples,
        seed=42,
        task_version=args.task_version,
        prompt_variant=args.prompt_variant,
    )
    test_data = generate_dataset(
        n_samples=args.test_samples,
        seed=99,
        task_version=args.task_version,
        prompt_variant=args.prompt_variant,
    )
    return train_data, test_data


def _mainline_4b_probe_data(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_data = generate_dataset(
        n_samples=args.probe_train_samples_4b,
        seed=42,
        task_version=args.task_version,
        prompt_variant=args.prompt_variant,
    )
    test_data = generate_exhaustive_dataset(
        seed=99,
        task_version=args.task_version,
        prompt_variant=args.prompt_variant,
    )[: args.test_samples]
    return train_data, test_data


def run_step7_12b_onset_sweep(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    sweep_layers: list[int],
    threshold: float,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step7_12b_onset_sweep"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    eval_ctx = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)
    per_layer: dict[str, Any] = {}

    for layer_idx in sweep_layers:
        source_sequences = cache_sequence_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            prompt_key="cf_prompt",
            desc=f"Phase2 step7 cache cf L{layer_idx}",
        )
        metrics = run_window_patching_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            source_sequences=source_sequences,
            source_prompt_key="cf_prompt",
            window_type="answer_onset",
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
            return_records=False,
        )
        per_layer[f"layer_{layer_idx}"] = metrics
        del source_sequences
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rate_rows = [
        {
            "layer": layer_idx,
            "flip_to_cf_rate": per_layer[f"layer_{layer_idx}"]["flip_to_cf_rate"],
            "cf_preferred_rate": per_layer[f"layer_{layer_idx}"]["cf_preferred_rate"],
            "mean_delta_logp": per_layer[f"layer_{layer_idx}"]["mean_delta_logp"],
        }
        for layer_idx in sweep_layers
    ]
    rate_df = pd.DataFrame(rate_rows)
    rate_df.to_csv(step_dir / "layer_sweep.csv", index=False)

    onset_layer = None
    onset_bracket = [None, None]
    largest_jump = {"from_layer": None, "to_layer": None, "delta_flip": None}
    previous_layer = None
    previous_rate = None
    for row in rate_rows:
        layer_idx = row["layer"]
        rate = row["flip_to_cf_rate"]
        if onset_layer is None and rate >= threshold:
            onset_layer = layer_idx
            onset_bracket = [previous_layer, layer_idx]
        if previous_rate is not None:
            delta = rate - previous_rate
            if largest_jump["delta_flip"] is None or delta > largest_jump["delta_flip"]:
                largest_jump = {
                    "from_layer": previous_layer,
                    "to_layer": layer_idx,
                    "delta_flip": float(delta),
                }
        previous_layer = layer_idx
        previous_rate = rate

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(rate_df["layer"], rate_df["flip_to_cf_rate"], marker="o", linewidth=2)
    ax.axhline(threshold, color="#C44536", linestyle="--", linewidth=1.5, label=f"threshold={threshold:.2f}")
    if onset_layer is not None:
        ax.axvline(onset_layer, color="#1B4965", linestyle=":", linewidth=1.5, label=f"onset={onset_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("flip_to_cf_rate")
    ax.set_title("12B answer_onset whole-residual sweep")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(step_dir / "layer_sweep.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    result = {
        "layers": sweep_layers,
        "window_type": "answer_onset",
        "threshold": threshold,
        "per_layer": per_layer,
        "operational_onset_layer": onset_layer,
        "onset_bracket": onset_bracket,
        "largest_jump": largest_jump,
    }
    _save_json(result_path, result)
    return result


def run_step8_12b_pc_contributions(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layer: int,
    pc_count: int,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step8_12b_pc_contributions"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step8 train L{target_layer}",
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step8 test L{target_layer}",
    )
    pca_info = compute_pca_basis(train_base, train_cf, rank=max(pc_count, 16))
    basis = pca_info["Vt"]
    true_diff = test_cf - test_base
    eval_ctx = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)

    single_pc: dict[str, Any] = {}
    cumulative: dict[str, Any] = {}
    for pc_index in range(pc_count):
        rank_key = f"pc{pc_index + 1}_only"
        single_pc[rank_key] = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, basis[pc_index:pc_index + 1]),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )

    for rank in range(1, pc_count + 1):
        cumulative[f"pc1_to_pc{rank}"] = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, basis[:rank]),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )

    orthogonal = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        deltas=true_diff - _project_rank_delta(true_diff, basis[:pc_count]),
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
    )

    cumulative_rates = [cumulative[f"pc1_to_pc{rank}"]["flip_to_cf_rate"] for rank in range(1, pc_count + 1)]
    single_rates = [single_pc[f"pc{rank}_only"]["flip_to_cf_rate"] for rank in range(1, pc_count + 1)]
    final_rate = cumulative_rates[-1] if cumulative_rates else 0.0
    dominant_prefix_rank = None
    if final_rate > 0:
        for rank, rate in enumerate(cumulative_rates, start=1):
            if rate >= 0.9 * final_rate:
                dominant_prefix_rank = rank
                break

    pair_synergy = None
    if len(cumulative_rates) >= 2:
        pair_synergy = cumulative_rates[1] - single_rates[0] - single_rates[1]

    if dominant_prefix_rank is not None and dominant_prefix_rank <= 2 and (pair_synergy or 0.0) > 0.05:
        structure_label = "hierarchical_pc1_pc2_dominant"
    else:
        structure_label = "distributed_across_mid_rank_pcs"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(np.arange(1, pc_count + 1), single_rates, color="#5B8E7D")
    axes[0].set_title("Single-PC causal flips")
    axes[0].set_xlabel("PC index")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].plot(np.arange(1, pc_count + 1), cumulative_rates, marker="o", color="#C44536")
    axes[1].axhline(orthogonal["flip_to_cf_rate"], color="#1B4965", linestyle="--", label="PC8+")
    axes[1].set_title("Cumulative PC causal flips")
    axes[1].set_xlabel("Prefix rank")
    axes[1].set_ylabel("flip_to_cf_rate")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(step_dir / "pc_contributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    result = {
        "target_layer": target_layer,
        "pc_count": pc_count,
        "explained_variance": pca_info["explained_variance"],
        "single_pc": single_pc,
        "cumulative": cumulative,
        "orthogonal_complement_pc8_plus": orthogonal,
        "dominant_prefix_rank": dominant_prefix_rank,
        "pc1_pc2_synergy": pair_synergy,
        "structure_label": structure_label,
    }
    _save_json(result_path, result)
    return result


def run_step9_12b_ood_refit(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    *,
    target_layer: int,
    target_rank: int,
    task_version: str,
    prompt_variant: str,
    train_samples: int,
    test_samples: int,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step9_12b_ood_refit"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    id_train_base, id_train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step9 ID train L{target_layer}",
    )
    id_basis = compute_pca_basis(id_train_base, id_train_cf, rank=max(target_rank, 16))["Vt"]

    variants: dict[str, Any] = {}
    for variant in DEFAULT_OOD_VARIANTS:
        variant_dir = step_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)

        train_ood = generate_ood_dataset(
            variant=variant,
            n_samples=train_samples,
            seed=42,
            task_version=task_version,
            prompt_variant=prompt_variant,
        )
        test_ood = generate_ood_dataset(
            variant=variant,
            n_samples=test_samples,
            seed=99,
            task_version=task_version,
            prompt_variant=prompt_variant,
        )
        train_base, train_cf = collect_paired_token_activations(
            model,
            tokenizer,
            train_ood,
            layer_idx=target_layer,
            hook_point="resid_post",
            desc_prefix=f"Phase2 step9 {variant} train L{target_layer}",
        )
        test_base, test_cf = collect_paired_token_activations(
            model,
            tokenizer,
            test_ood,
            layer_idx=target_layer,
            hook_point="resid_post",
            desc_prefix=f"Phase2 step9 {variant} test L{target_layer}",
        )
        ood_basis = compute_pca_basis(train_base, train_cf, rank=max(target_rank, 16))["Vt"]
        true_diff = test_cf - test_base
        eval_ctx = _build_eval_context(model, tokenizer, test_ood, batch_size=batch_size)

        id_direct = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_ood,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, id_basis[:target_rank]),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )
        ood_refit = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_ood,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, ood_basis[:target_rank]),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )
        overlap = _subspace_overlap(id_basis, ood_basis, target_rank)
        refit_gain = ood_refit["flip_to_cf_rate"] - id_direct["flip_to_cf_rate"]
        basis_mismatch_like = bool(refit_gain > 0.05 and overlap["mean_cosine_sq"] < 0.9)

        variant_result = {
            "target_layer": target_layer,
            "target_rank": target_rank,
            "id_direct": id_direct,
            "ood_refit": ood_refit,
            "subspace_overlap": overlap,
            "refit_gain": refit_gain,
            "basis_mismatch_like": basis_mismatch_like,
        }
        variants[variant] = variant_result
        _save_json(variant_dir / "summary.json", variant_result)

    summary = {
        "target_layer": target_layer,
        "target_rank": target_rank,
        "variants": variants,
    }
    _save_json(result_path, summary)
    return summary


def run_step10_qwen_representation(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layer: int,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step10_qwen_representation"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step10 train L{target_layer}",
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step10 test L{target_layer}",
    )
    pca_info = compute_pca_basis(train_base, train_cf, rank=max(DEFAULT_QWEN_PCA_RANKS))
    basis = pca_info["Vt"]
    true_diff = test_cf - test_base
    eval_ctx = _build_eval_context(model, tokenizer, test_data, batch_size=batch_size)

    pca_rank_results: dict[str, Any] = {}
    for rank in DEFAULT_QWEN_PCA_RANKS:
        pca_rank_results[f"rank_{rank}"] = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, basis[:rank]),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )

    logreg_metrics = _fit_classifier_metrics(train_base, [s["rule2_id"] for s in train_data], test_base, [
        s["rule2_id"] for s in test_data
    ], model_type="logreg")
    mlp_metrics = _fit_classifier_metrics(train_base, [s["rule2_id"] for s in train_data], test_base, [
        s["rule2_id"] for s in test_data
    ], model_type="mlp")

    das_results: dict[str, Any] = {}
    for dim in DEFAULT_QWEN_DAS_DIMS:
        directions = _compute_das_directions(train_base, train_cf, train_data, dim)
        if directions is None:
            continue
        das_results[f"dim_{directions.shape[0]}"] = run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=target_layer,
            hook_point="resid_post",
            deltas=_project_rank_delta(true_diff, directions),
            baseline_outputs=eval_ctx["baseline_outputs"],
            gold_base_ids=eval_ctx["gold_base_ids"],
            gold_cf_ids=eval_ctx["gold_cf_ids"],
        )

    linear_candidates = [entry["flip_to_cf_rate"] for entry in pca_rank_results.values()] + [
        entry["flip_to_cf_rate"] for entry in das_results.values()
    ]
    max_linear_flip = max(linear_candidates) if linear_candidates else 0.0

    if max_linear_flip > 0.05:
        overall = "high_rank_linear"
    elif mlp_metrics["test_acc"] >= 0.99 and logreg_metrics["test_acc"] < 0.95:
        overall = "non_linear"
    else:
        overall = "truly_distributed_beyond_any_low_dim_structure"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(
        DEFAULT_QWEN_PCA_RANKS,
        [pca_rank_results[f"rank_{rank}"]["flip_to_cf_rate"] for rank in DEFAULT_QWEN_PCA_RANKS],
        marker="o",
        color="#C44536",
    )
    axes[0].set_title("Qwen high-rank PCA sweep")
    axes[0].set_xlabel("PCA rank")
    axes[0].set_ylabel("flip_to_cf_rate")
    axes[0].grid(True, alpha=0.25)

    probe_names = ["logreg", "mlp"]
    probe_accs = [logreg_metrics["test_acc"], mlp_metrics["test_acc"]]
    axes[1].bar(probe_names, probe_accs, color=["#5B8E7D", "#1B4965"])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Qwen decode accuracy at L32")
    axes[1].set_ylabel("test_acc")
    axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(step_dir / "qwen_representation_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    result = {
        "target_layer": target_layer,
        "pca_high_rank": pca_rank_results,
        "logreg_probe": logreg_metrics,
        "mlp_probe": mlp_metrics,
        "das": das_results,
        "max_linear_flip": max_linear_flip,
        "overall": overall,
    }
    _save_json(result_path, result)
    return result


def _sample_same_r2_layers(onset_layer: int, num_layers: int) -> list[int]:
    proposal = [17, 24, onset_layer - 2, onset_layer - 1, onset_layer, onset_layer + 1]
    valid = [layer for layer in proposal if 0 <= layer < num_layers]
    return sorted(dict.fromkeys(valid))


def run_step12_12b_writer_audit(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    target_layer: int,
    target_rank: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step12_12b_writer_audit"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    train_base, train_cf = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step12 train L{target_layer}",
    )
    test_base, test_cf = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=target_layer,
        hook_point="resid_post",
        desc_prefix=f"Phase2 step12 test L{target_layer}",
    )
    basis = compute_pca_basis(train_base, train_cf, rank=max(target_rank, 16))["Vt"][:target_rank]
    base_positions = [compute_token_positions(sample["prompt"], tokenizer) for sample in test_data]
    cf_positions = [compute_token_positions(sample["cf_prompt"], tokenizer) for sample in test_data]

    candidate_results: dict[str, Any] = {}
    labels = []
    erasures = []
    for candidate_layer in range(target_layer - 2, target_layer + 3):
        if candidate_layer < 0 or candidate_layer >= len(_get_layers(model)):
            continue
        for hook_point in ["attn_out", "mlp_out"]:
            label = f"L{candidate_layer}_{hook_point}"
            source_sequences = cache_sequence_activations(
                model,
                tokenizer,
                test_data,
                layer_idx=candidate_layer,
                hook_point=hook_point,
                prompt_key="prompt",
                desc=f"Phase2 step12 cache {label}",
            )
            intervened = _capture_target_with_candidate_intervention(
                model,
                tokenizer,
                test_data,
                target_layer=target_layer,
                candidate_layer=candidate_layer,
                candidate_hook_point=hook_point,
                source_sequences=source_sequences,
                base_positions=base_positions,
                cf_positions=cf_positions,
            )
            metrics = _compute_rank_erasure(test_base, test_cf, intervened, basis)
            candidate_results[label] = metrics
            labels.append(label)
            erasures.append(metrics["mean_rank_erasure"])
            del source_sequences
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    best_label, best_metrics = max(candidate_results.items(), key=lambda item: item[1]["mean_rank_erasure"])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(np.arange(len(labels)), erasures, color="#5B8E7D")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"rank-{target_rank} erasure")
    ax.set_title("12B writer audit expansion")
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(step_dir / "writer_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    result = {
        "target_layer": target_layer,
        "target_rank": target_rank,
        "candidate_results": candidate_results,
        "best_candidate": {"label": best_label, **best_metrics},
    }
    _save_json(result_path, result)
    return result


def run_step13_probe_confidence(
    args: argparse.Namespace,
    *,
    onset_layer_12b: int,
    output_dir: Path,
) -> dict[str, Any]:
    step_dir = output_dir / "step13_probe_confidence"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {}

    jobs = [
        {
            "model_name": "gemma3_4b_it",
            "train_data": _mainline_4b_probe_data(args)[0],
            "test_data": _mainline_4b_probe_data(args)[1],
            "layers": None,
            "batch_size": args.batch_size_4b,
        },
        {
            "model_name": "gemma3_12b_it",
            "train_data": generate_dataset(
                n_samples=args.probe_train_samples_cross_model,
                seed=42,
                task_version=args.task_version,
                prompt_variant=args.prompt_variant,
            ),
            "test_data": generate_dataset(
                n_samples=args.test_samples,
                seed=99,
                task_version=args.task_version,
                prompt_variant=args.prompt_variant,
            ),
            "layers": sorted(
                set(load_model_config("gemma3_12b_it")["core_replication"]["probe_layers"] + [onset_layer_12b])
            ),
            "batch_size": args.batch_size_cross_model,
        },
        {
            "model_name": "qwen25_3b_instruct",
            "train_data": generate_dataset(
                n_samples=args.probe_train_samples_cross_model,
                seed=42,
                task_version=args.task_version,
                prompt_variant=args.prompt_variant,
            ),
            "test_data": generate_dataset(
                n_samples=args.test_samples,
                seed=99,
                task_version=args.task_version,
                prompt_variant=args.prompt_variant,
            ),
            "layers": load_model_config("qwen25_3b_instruct")["core_replication"]["probe_layers"],
            "batch_size": args.batch_size_cross_model,
        },
    ]

    for job in jobs:
        model_name = job["model_name"]
        model_dir = step_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_result_path = model_dir / "summary.json"

        if model_result_path.exists():
            all_results[model_name] = _load_json(model_result_path)
            continue

        model, tokenizer, _ = load_model_from_config(model_name)
        try:
            total_layers = len(_get_layers(model))
            target_layers = job["layers"] or list(range(total_layers))
            train_features = _collect_position_activations(
                model,
                tokenizer,
                job["train_data"],
                target_layers,
                position_name=DEFAULT_POSITION,
                desc=f"Phase2 step13 {model_name} train",
                batch_size=job["batch_size"],
            )
            test_features = _collect_position_activations(
                model,
                tokenizer,
                job["test_data"],
                target_layers,
                position_name=DEFAULT_POSITION,
                desc=f"Phase2 step13 {model_name} test",
                batch_size=job["batch_size"],
            )

            per_layer: dict[str, Any] = {}
            rows = []
            for layer_idx in target_layers:
                X_train = np.asarray(train_features[layer_idx]["X"], dtype=np.float32)
                X_test = np.asarray(test_features[layer_idx]["X"], dtype=np.float32)
                y_train = train_features[layer_idx]["y"]
                y_test = test_features[layer_idx]["y"]
                if len(X_train) < 10 or len(X_test) < 5:
                    continue

                metrics = _fit_classifier_metrics(X_train, y_train, X_test, y_test, model_type="logreg")
                readable = metrics["test_acc"] > metrics["chance"] + 0.15
                if readable and metrics["test_confidence"]["mean_max_proba"] >= 0.8:
                    confidence_label = "readable_and_confident"
                elif readable:
                    confidence_label = "readable_but_uncertain"
                else:
                    confidence_label = "weak_readout"

                entry = {
                    "layer": layer_idx,
                    "depth": layer_idx / max(total_layers - 1, 1),
                    "confidence_label": confidence_label,
                    **metrics,
                }
                per_layer[f"layer_{layer_idx}"] = entry
                rows.append(
                    {
                        "layer": layer_idx,
                        "depth": entry["depth"],
                        "test_acc": metrics["test_acc"],
                        "chance": metrics["chance"],
                        "mean_max_proba": metrics["test_confidence"]["mean_max_proba"],
                        "mean_true_class_proba": metrics["test_confidence"]["mean_true_class_proba"],
                        "confidence_label": confidence_label,
                    }
                )

            df = pd.DataFrame(rows)
            if not df.empty:
                df.to_csv(model_dir / "probe_confidence.csv", index=False)
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
                axes[0].plot(df["layer"], df["test_acc"], marker="o", color="#1B4965")
                axes[0].axhline(df["chance"].iloc[0], color="gray", linestyle="--", alpha=0.5)
                axes[0].set_title(f"{model_name} probe accuracy")
                axes[0].set_xlabel("Layer")
                axes[0].set_ylabel("test_acc")
                axes[0].grid(True, alpha=0.25)

                axes[1].plot(df["layer"], df["mean_max_proba"], marker="o", color="#C44536")
                axes[1].set_title(f"{model_name} probe confidence")
                axes[1].set_xlabel("Layer")
                axes[1].set_ylabel("mean max predict_proba")
                axes[1].grid(True, alpha=0.25)
                plt.tight_layout()
                fig.savefig(model_dir / "probe_confidence.png", dpi=180, bbox_inches="tight")
                plt.close(fig)

            all_results[model_name] = {
                "layers": target_layers,
                "position": DEFAULT_POSITION,
                "per_layer": per_layer,
            }
            _save_json(model_result_path, all_results[model_name])
        finally:
            _release_model(model, tokenizer)

    _save_json(result_path, all_results)
    return all_results


def _resolve_12b_target_layer(
    args: argparse.Namespace,
    summary: dict[str, Any],
    *,
    output_dir: Path,
) -> int:
    if args.twelve_b_target_layer is not None:
        return args.twelve_b_target_layer
    if "step7_12b_onset_sweep" in summary:
        onset = summary["step7_12b_onset_sweep"].get("operational_onset_layer")
        if onset is not None:
            return int(onset)
    step7_path = output_dir / "step7_12b_onset_sweep" / "summary.json"
    if step7_path.exists():
        onset = _load_json(step7_path).get("operational_onset_layer")
        if onset is not None:
            return int(onset)
    raise ValueError("12B target layer is unresolved. Run step 7 first or pass --twelve-b-target-layer.")


def _build_decision_points(summary: dict[str, Any]) -> dict[str, Any]:
    decision_points: dict[str, Any] = {}
    if "step7_12b_onset_sweep" in summary:
        step7 = summary["step7_12b_onset_sweep"]
        decision_points["12b_boundary"] = {
            "operational_onset_layer": step7.get("operational_onset_layer"),
            "onset_bracket": step7.get("onset_bracket"),
            "largest_jump": step7.get("largest_jump"),
        }
    if "step8_12b_pc_contributions" in summary:
        step8 = summary["step8_12b_pc_contributions"]
        decision_points["12b_pc_structure"] = {
            "structure_label": step8.get("structure_label"),
            "dominant_prefix_rank": step8.get("dominant_prefix_rank"),
            "pc1_pc2_synergy": step8.get("pc1_pc2_synergy"),
        }
    if "step10_qwen_representation" in summary:
        step10 = summary["step10_qwen_representation"]
        decision_points["qwen_representation"] = {
            "overall": step10.get("overall"),
            "max_linear_flip": step10.get("max_linear_flip"),
            "mlp_test_acc": step10.get("mlp_probe", {}).get("test_acc"),
            "logreg_test_acc": step10.get("logreg_probe", {}).get("test_acc"),
        }
    return decision_points


def main() -> None:
    configure_hf_environment()
    args = parse_args()
    output_dir = _prepare_output_dir(args)

    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        summary = _load_json(summary_path)
    else:
        summary = {
            "config": {
                "steps": args.steps,
                "task_version": args.task_version,
                "prompt_variant": args.prompt_variant,
                "train_samples": args.train_samples,
                "test_samples": args.test_samples,
                "probe_train_samples_4b": args.probe_train_samples_4b,
                "probe_train_samples_cross_model": args.probe_train_samples_cross_model,
                "batch_size_4b": args.batch_size_4b,
                "batch_size_cross_model": args.batch_size_cross_model,
                "twelve_b_sweep_layers": args.twelve_b_sweep_layers,
                "twelve_b_target_layer_override": args.twelve_b_target_layer,
                "qwen_target_layer": args.qwen_target_layer,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        }
        _write_bundle_summary(output_dir, summary)

    train_data_cross, test_data_cross = _cross_model_data(args)

    need_12b = any(step in args.steps for step in ["7", "8", "9", "11", "12"])
    if need_12b:
        model_12b, tokenizer_12b, _ = load_model_from_config("gemma3_12b_it")
        try:
            if "7" in args.steps:
                summary["step7_12b_onset_sweep"] = run_step7_12b_onset_sweep(
                    model_12b,
                    tokenizer_12b,
                    test_data_cross,
                    sweep_layers=args.twelve_b_sweep_layers,
                    threshold=args.onset_threshold,
                    batch_size=args.batch_size_cross_model,
                    output_dir=output_dir,
                )
                _write_bundle_summary(output_dir, summary)

            target_layer_12b = _resolve_12b_target_layer(args, summary, output_dir=output_dir)

            if "8" in args.steps:
                summary["step8_12b_pc_contributions"] = run_step8_12b_pc_contributions(
                    model_12b,
                    tokenizer_12b,
                    train_data_cross,
                    test_data_cross,
                    target_layer=target_layer_12b,
                    pc_count=DEFAULT_12B_PC_COUNT,
                    batch_size=args.batch_size_cross_model,
                    output_dir=output_dir,
                )
                _write_bundle_summary(output_dir, summary)

            if "9" in args.steps:
                summary["step9_12b_ood_refit"] = run_step9_12b_ood_refit(
                    model_12b,
                    tokenizer_12b,
                    train_data_cross,
                    target_layer=target_layer_12b,
                    target_rank=DEFAULT_12B_PC_COUNT,
                    task_version=args.task_version,
                    prompt_variant=args.prompt_variant,
                    train_samples=args.train_samples,
                    test_samples=args.test_samples,
                    batch_size=args.batch_size_cross_model,
                    output_dir=output_dir,
                )
                _write_bundle_summary(output_dir, summary)

            if "11" in args.steps:
                summary["step11_12b_same_r2_control"] = _run_same_r2_control(
                    model_12b,
                    tokenizer_12b,
                    test_data_cross,
                    _sample_same_r2_layers(target_layer_12b, len(_get_layers(model_12b))),
                    batch_size=args.batch_size_cross_model,
                    output_dir=output_dir / "step11_12b_same_r2_control",
                )
                _write_bundle_summary(output_dir, summary)

            if "12" in args.steps:
                summary["step12_12b_writer_audit"] = run_step12_12b_writer_audit(
                    model_12b,
                    tokenizer_12b,
                    train_data_cross,
                    test_data_cross,
                    target_layer=target_layer_12b,
                    target_rank=DEFAULT_12B_PC_COUNT,
                    output_dir=output_dir,
                )
                _write_bundle_summary(output_dir, summary)
        finally:
            _release_model(model_12b, tokenizer_12b)

    if "10" in args.steps:
        model_qwen, tokenizer_qwen, _ = load_model_from_config("qwen25_3b_instruct")
        try:
            summary["step10_qwen_representation"] = run_step10_qwen_representation(
                model_qwen,
                tokenizer_qwen,
                train_data_cross,
                test_data_cross,
                target_layer=args.qwen_target_layer,
                batch_size=args.batch_size_cross_model,
                output_dir=output_dir,
            )
            _write_bundle_summary(output_dir, summary)
        finally:
            _release_model(model_qwen, tokenizer_qwen)

    if "13" in args.steps:
        target_layer_12b = _resolve_12b_target_layer(args, summary, output_dir=output_dir)
        summary["step13_probe_confidence"] = run_step13_probe_confidence(
            args,
            onset_layer_12b=target_layer_12b,
            output_dir=output_dir,
        )
        _write_bundle_summary(output_dir, summary)

    summary["decision_points"] = _build_decision_points(summary)
    _write_bundle_summary(output_dir, summary)
    print(f"Phase 2 diagnostics complete: {output_dir}")


if __name__ == "__main__":
    main()
