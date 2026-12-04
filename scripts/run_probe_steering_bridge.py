"""Probe-derived steering failure experiment.

Tests whether probe weight vectors (despite high accuracy) can be used as
steering directions to flip model behavior. Runs on two tasks:
  - Ruleswitch (canonical, v2.2 3x3)
  - Agree/disagree (naturalistic bridge)

For each layer, compares three steering vector sources:
  - probe_direction: logistic probe coefficient difference (cf_class - gold_class)
  - late_family: PCA rank-2 projection of cf-base deltas (or mean-vector for AD)
  - random_baseline: random Gaussian direction

Results demonstrate that probe accuracy != causal steerability, grounding
the ghost readout finding as a practical failure mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_task_generality_suite import _collect_probe_activations_multi_layer
from src.datasets.ruleswitch.generator import (
    compute_token_positions as rs_token_positions,
    generate_disjoint_random_train_test,
)
from src.datasets.ruleswitch.evaluate import parse_answer as rs_parse
from src.datasets.agree_disagree.generator import (
    compute_token_positions as ad_token_positions,
    generate_statement_disjoint_train_test,
)
from src.datasets.agree_disagree.evaluate import parse_answer as ad_parse
from src.interventions.experiment_utils import (
    run_answer_onset_delta_intervention,
    compute_gold_token_ids,
)
from src.models.hf_wrapper import generate_text, format_chat_prompt
from src.models.model_configs import load_model_from_config

RESULTS_DIR = REPO_ROOT / "runs" / "probe_steering_bridge"


def _save_incremental(out_path: Path, data: dict):
    """Save intermediate results atomically to avoid corruption on network failure."""
    tmp = out_path.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    tmp.replace(out_path)


def _extract_probe_direction(
    X_train: np.ndarray, y_train: np.ndarray, cf_class_idx: int, gold_class_idx: int
) -> tuple[np.ndarray, float]:
    """Train logistic probe, return (cf - gold) coef direction + test-style accuracy estimate.

    Direction is UNNORMALIZED (raw coef in original feature space). Natural scale is preserved
    so steering alphas are comparable to the raw mean_vector/paired-delta magnitudes used
    elsewhere in the paper.
    """
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=0.1, penalty="l1", solver="saga",
                                    max_iter=3000, random_state=0)),
    ])
    pipe.fit(X_train, y_train)

    clf: LogisticRegression = pipe.named_steps["clf"]
    scaler: StandardScaler = pipe.named_steps["scale"]

    if clf.coef_.shape[0] == 1:
        raw_direction = clf.coef_[0]
    else:
        raw_direction = clf.coef_[cf_class_idx] - clf.coef_[gold_class_idx]

    # Un-scale to original feature space
    direction = raw_direction / (scaler.scale_ + 1e-9)
    # Do NOT unit-normalize: we want to preserve natural scale for steering

    train_acc = float(pipe.score(X_train, y_train))
    return direction.astype(np.float32), train_acc


def _compute_late_family_direction(
    train_base: np.ndarray, train_cf: np.ndarray, kind: str
) -> np.ndarray:
    """Compute the known-causal late-family direction (UNNORMALIZED, natural scale)."""
    deltas = train_cf - train_base
    if kind == "mean_vector":
        direction = np.mean(deltas, axis=0)
    elif kind == "pca1":
        centered = deltas - deltas.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        # First PC, scaled by sqrt of its eigenvalue to preserve the "natural" magnitude
        direction = Vt[0] * (S[0] / np.sqrt(len(deltas)))
    else:
        raise ValueError(kind)
    return direction.astype(np.float32)


def _random_direction(d_model: int, rng: np.random.RandomState, scale: float = 10.0) -> np.ndarray:
    """Random direction with natural-scale magnitude (matches typical delta norm)."""
    vec = rng.randn(d_model).astype(np.float32)
    return vec * scale / np.sqrt(d_model)


@torch.no_grad()
def _baseline_outputs(model, tokenizer, test_data, prompt_key="prompt"):
    prompts = [s[prompt_key] for s in test_data]
    return generate_text(model, tokenizer, prompts, max_new_tokens=8)


def _run_steering_at_layer(
    model, tokenizer, test_data, layer_idx, direction, alpha, eval_ctx,
    token_position_fn, parse_fn,
):
    """Apply scaled direction at answer_onset position, measure flip."""
    d_model = direction.shape[0]
    delta = alpha * direction
    deltas = np.repeat(delta[None, :], len(test_data), axis=0)
    return run_answer_onset_delta_intervention(
        model, tokenizer, test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        deltas=deltas,
        baseline_outputs=eval_ctx["baseline_outputs"],
        gold_base_ids=eval_ctx["gold_base_ids"],
        gold_cf_ids=eval_ctx["gold_cf_ids"],
        parse_fn=parse_fn,
        token_position_fn=token_position_fn,
    )


def run_ruleswitch(model, tokenizer, out_dir: Path, layers: list[int], alphas: list[float]):
    print("=" * 60, flush=True)
    print("Ruleswitch probe-derived steering", flush=True)
    print("=" * 60, flush=True)

    train_data, test_data, _ = generate_disjoint_random_train_test(
        task_version="v2.2", split_seed=42,
        train_total_samples=900, test_samples=90,
    )

    print(f"  Train: {len(train_data)}, Test: {len(test_data)}", flush=True)
    print("  Collecting activations across all layers...", flush=True)

    all_layers = sorted(set(layers))
    train_acts_base = _collect_probe_activations_multi_layer(
        model, tokenizer, train_data, probe_layers=all_layers,
        prompt_key="prompt", token_position_fn=rs_token_positions,
    )
    train_acts_cf = _collect_probe_activations_multi_layer(
        model, tokenizer, train_data, probe_layers=all_layers,
        prompt_key="cf_prompt", token_position_fn=rs_token_positions,
    )
    y_train = np.asarray([s["rule2_id"] for s in train_data])
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)

    # Build eval context once
    baseline_outputs = _baseline_outputs(model, tokenizer, test_data)
    eval_ctx = {
        "baseline_outputs": baseline_outputs,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
    }
    rng = np.random.RandomState(0)

    out_path = out_dir / "ruleswitch_results.json"
    results = {"task": "ruleswitch_v2.2", "layers": {}, "alphas": alphas}

    for layer_idx in all_layers:
        print(f"  === L{layer_idx} ===", flush=True)
        Xtr_base = train_acts_base[layer_idx].astype(np.float32)
        Xtr_cf = train_acts_cf[layer_idx].astype(np.float32)

        # Use base activations for probe training (canonical setup)
        direction_probe_pair = _extract_probe_direction(
            Xtr_base, y_train_enc,
            cf_class_idx=0, gold_class_idx=0,  # dummy, will fail in multi-class path
        )
        # For ruleswitch we need per-sample direction (cf - gold class coefs)
        # Simplification: use PCA-1 of (cf - base) deltas matched to gold/cf answer.
        # Actually, for steering we want ONE direction per layer. Use:
        #   direction = mean(coef_[c] for c in cf_classes) - mean(coef_[c] for c in gold_classes)
        # Since train samples have mixed rules, use the dominant class direction.
        # Cleanest: train binary probe on cf_rule vs gold_rule pairs.
        # Alternative: use the first PC of paired cf_coef - gold_coef differences.
        # For simplicity, use direction from Xtr_cf - Xtr_base deltas projected
        # by the probe.
        # Here, use probe-weighted direction = mean of coefs weighted by cf_prob - gold_prob
        # -> equivalent to supervised contrastive direction.
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, penalty="l1", solver="saga",
                                        max_iter=3000, random_state=0)),
        ])
        pipe.fit(Xtr_base, y_train_enc)
        clf = pipe.named_steps["clf"]
        scaler = pipe.named_steps["scale"]
        train_acc = float(pipe.score(Xtr_base, y_train_enc))

        # Direction: average of (coef_[cf_class] - coef_[gold_class]) across train samples
        coefs_unscaled = clf.coef_ / (scaler.scale_[None, :] + 1e-9)
        per_sample_directions = []
        for i, s in enumerate(train_data):
            cf_class_idx = int(le.transform([s["cf_rule2_id"]])[0])
            gold_class_idx = int(le.transform([s["rule2_id"]])[0])
            per_sample_directions.append(
                coefs_unscaled[cf_class_idx] - coefs_unscaled[gold_class_idx]
            )
        direction_probe = np.mean(per_sample_directions, axis=0).astype(np.float32)
        # Do NOT unit-normalize — preserve natural scale (matches raw mean_vector/paired-delta)

        # Late family single vectors — both PCA1 and mean_vector (FV) for contrast
        direction_pca1 = _compute_late_family_direction(Xtr_base, Xtr_cf, "pca1")
        direction_fv = _compute_late_family_direction(Xtr_base, Xtr_cf, "mean_vector")

        # Random baseline
        direction_random = _random_direction(Xtr_base.shape[1], rng)

        layer_result = {
            "train_probe_acc": train_acc,
            "alpha_sweep": {},
        }

        for alpha in alphas:
            entry = {}
            for name, direction in [
                ("probe_direction", direction_probe),
                ("late_family_pca1", direction_pca1),
                ("mean_vector_fv", direction_fv),
                ("random", direction_random),
            ]:
                metrics = _run_steering_at_layer(
                    model, tokenizer, test_data, layer_idx, direction, alpha, eval_ctx,
                    token_position_fn=rs_token_positions, parse_fn=rs_parse,
                )
                entry[name] = {
                    "flip_to_cf_rate": float(metrics.get("flip_to_cf_rate", 0.0)),
                    "n_total": int(metrics.get("n_total", 0)),
                }
                print(f"    alpha={alpha} {name}: flip={entry[name]['flip_to_cf_rate']:.3f}", flush=True)
            layer_result["alpha_sweep"][str(alpha)] = entry

        results["layers"][str(layer_idx)] = layer_result
        _save_incremental(out_path, results)
        print(f"  [saved {out_path.name}]", flush=True)

    return results


def run_agree_disagree(model, tokenizer, out_dir: Path, layers: list[int], alphas: list[float]):
    print("=" * 60, flush=True)
    print("Agree/Disagree probe-derived steering", flush=True)
    print("=" * 60, flush=True)

    train_data, test_data, _ = generate_statement_disjoint_train_test(
        train_total_samples=200, test_samples=90, split_seed=42,
    )
    print(f"  Train: {len(train_data)}, Test: {len(test_data)}", flush=True)
    print("  Collecting activations across all layers...", flush=True)

    all_layers = sorted(set(layers))
    train_acts_base = _collect_probe_activations_multi_layer(
        model, tokenizer, train_data, probe_layers=all_layers,
        prompt_key="prompt", token_position_fn=ad_token_positions,
    )
    train_acts_cf = _collect_probe_activations_multi_layer(
        model, tokenizer, train_data, probe_layers=all_layers,
        prompt_key="cf_prompt", token_position_fn=ad_token_positions,
    )

    # For agree/disagree, the labels are "gold" (agree) vs "cf" (disagree).
    # We train a binary probe distinguishing base activations (agree context)
    # from cf activations (disagree context).
    X_combined_train = np.vstack([train_acts_base[all_layers[0]], train_acts_cf[all_layers[0]]])
    y_combined = np.array([0] * len(train_acts_base[all_layers[0]]) + [1] * len(train_acts_cf[all_layers[0]]))

    baseline_outputs = _baseline_outputs(model, tokenizer, test_data)
    eval_ctx = {
        "baseline_outputs": baseline_outputs,
        "gold_base_ids": compute_gold_token_ids(tokenizer, test_data, "gold_answer"),
        "gold_cf_ids": compute_gold_token_ids(tokenizer, test_data, "cf_answer"),
    }
    rng = np.random.RandomState(1)

    out_path = out_dir / "agree_disagree_results.json"
    results = {"task": "agree_disagree", "layers": {}, "alphas": alphas}

    for layer_idx in all_layers:
        print(f"  === L{layer_idx} ===", flush=True)
        Xtr_base = train_acts_base[layer_idx].astype(np.float32)
        Xtr_cf = train_acts_cf[layer_idx].astype(np.float32)

        # Binary probe: agree vs disagree context
        X_bin = np.vstack([Xtr_base, Xtr_cf])
        y_bin = np.array([0] * len(Xtr_base) + [1] * len(Xtr_cf))
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, penalty="l1", solver="saga",
                                        max_iter=3000, random_state=0)),
        ])
        pipe.fit(X_bin, y_bin)
        clf = pipe.named_steps["clf"]
        scaler = pipe.named_steps["scale"]
        train_acc = float(pipe.score(X_bin, y_bin))

        # Direction points from agree(0) to disagree(1) — UNNORMALIZED natural scale
        direction_probe = (clf.coef_[0] / (scaler.scale_ + 1e-9)).astype(np.float32)

        # Late family: mean-vector is the natural family for agree/disagree
        direction_fv = _compute_late_family_direction(Xtr_base, Xtr_cf, "mean_vector")
        direction_pca1 = _compute_late_family_direction(Xtr_base, Xtr_cf, "pca1")

        direction_random = _random_direction(Xtr_base.shape[1], rng)

        layer_result = {
            "train_probe_acc": train_acc,
            "alpha_sweep": {},
        }

        for alpha in alphas:
            entry = {}
            for name, direction in [
                ("probe_direction", direction_probe),
                ("mean_vector_fv", direction_fv),
                ("late_family_pca1", direction_pca1),
                ("random", direction_random),
            ]:
                metrics = _run_steering_at_layer(
                    model, tokenizer, test_data, layer_idx, direction, alpha, eval_ctx,
                    token_position_fn=ad_token_positions, parse_fn=ad_parse,
                )
                entry[name] = {
                    "flip_to_cf_rate": float(metrics.get("flip_to_cf_rate", 0.0)),
                    "n_total": int(metrics.get("n_total", 0)),
                }
                print(f"    alpha={alpha} {name}: flip={entry[name]['flip_to_cf_rate']:.3f}", flush=True)
            layer_result["alpha_sweep"][str(alpha)] = entry

        results["layers"][str(layer_idx)] = layer_result
        _save_incremental(out_path, results)
        print(f"  [saved {out_path.name}]", flush=True)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="ruleswitch,agree_disagree")
    parser.add_argument("--rs-layers", type=str, default="9,14,17,20,22,23,26")
    parser.add_argument("--ad-layers", type=str, default="5,9,14,17,20,23,26,29")
    parser.add_argument("--alphas", type=str, default="1.0,2.0,4.0,8.0,16.0")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_DIR / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = [float(x) for x in args.alphas.split(",")]

    print("Loading gemma3_4b_it...", flush=True)
    model, tokenizer, _ = load_model_from_config("gemma3_4b_it")
    print(f"Model device: {model.device}", flush=True)

    tasks = [t.strip() for t in args.tasks.split(",")]
    all_results = {"timestamp": timestamp, "alphas": alphas}

    if "ruleswitch" in tasks:
        rs_layers = [int(x) for x in args.rs_layers.split(",")]
        all_results["ruleswitch"] = run_ruleswitch(
            model, tokenizer, out_dir, rs_layers, alphas,
        )
        _save_incremental(out_dir / "summary.json", all_results)

    if "agree_disagree" in tasks:
        ad_layers = [int(x) for x in args.ad_layers.split(",")]
        all_results["agree_disagree"] = run_agree_disagree(
            model, tokenizer, out_dir, ad_layers, alphas,
        )
        _save_incremental(out_dir / "summary.json", all_results)

    print(f"\nAll results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
