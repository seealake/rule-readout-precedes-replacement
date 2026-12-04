"""Experiment A: Probe selectivity controls + conditional probing.

For 4B and 12B, tests whether pre-boundary probe accuracy reflects genuine
rule-state encoding or surface cues, using:
  Layer 1 — Selectivity controls: real rule-state vs random / surface labels
  Layer 2 — Conditional probing: residualize Layer-0 info, test residual probe
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiment_runner_utils import fit_probe_classifier as _fit_probe, load_canonical_seed_split
from scripts.run_task_generality_suite import _collect_probe_activations_multi_layer
from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    generate_disjoint_random_train_test,
)
from src.models.model_configs import load_model_from_config

DIRECTION3_4B = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
READABLE_MARGIN = 0.15
RESULTS_DIR = REPO_ROOT / "runs" / "probe_selectivity"


def _load_or_generate_split(
    direction3_subdir: str | None, seed: int,
) -> tuple[list[dict], list[dict]]:
    """Load canonical split if available, else generate fresh."""
    if direction3_subdir:
        d3 = Path(direction3_subdir)
        if not d3.is_absolute():
            d3 = REPO_ROOT / d3
        check_path = d3 / f"seed_{seed}" / "datasets" / "test.json"
        if check_path.exists():
            train_data, test_data, *_ = load_canonical_seed_split(d3, seed)
            return train_data, test_data

    train_data, test_data, _ = generate_disjoint_random_train_test(
        task_version="v2.2",
        split_seed=seed,
        train_total_samples=900,
        test_samples=90,
    )
    return train_data, test_data


def _surface_labels(dataset: list[dict]) -> np.ndarray:
    """Extract surface-level labels: the gold_answer token identity."""
    return np.asarray([s["gold_answer"] for s in dataset])


def _random_labels(real_labels: np.ndarray, seed: int) -> np.ndarray:
    """Shuffle real labels to break correlation while preserving distribution."""
    rng = np.random.RandomState(seed)
    shuffled = real_labels.copy()
    rng.shuffle(shuffled)
    return shuffled


def _input_labels(dataset: list[dict]) -> np.ndarray:
    """Extract the post-query input as a surface feature."""
    return np.asarray([s.get("post_query_input", s.get("post_query", "?")) for s in dataset])


def run_selectivity_for_model(
    model_config: str,
    direction3_subdir: str | None,
    probe_layers: list[int],
    seeds: list[int],
    output_dir: Path,
    smoke: bool = False,
) -> dict:
    """Run selectivity controls for one model."""
    model, tokenizer, _ = load_model_from_config(model_config)
    results = {"model": model_config, "seeds": {}, "aggregate": {}}

    try:
        for seed in seeds:
            print(f"\n--- {model_config} seed {seed} ---", flush=True)
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            train_data, test_data = _load_or_generate_split(direction3_subdir, seed)
            if smoke:
                train_data = train_data[:128]
                test_data = test_data[:24]

            y_rule_train = np.asarray([s["rule2_id"] for s in train_data])
            y_rule_test = np.asarray([s["rule2_id"] for s in test_data])
            y_surface_train = _surface_labels(train_data)
            y_surface_test = _surface_labels(test_data)
            y_random_train = _random_labels(y_rule_train, seed)
            y_random_test = _random_labels(y_rule_test, seed + 99999)
            y_input_train = _input_labels(train_data)
            y_input_test = _input_labels(test_data)

            print("  Collecting activations...", flush=True)
            train_acts = _collect_probe_activations_multi_layer(
                model, tokenizer, train_data,
                probe_layers=probe_layers,
                prompt_key="prompt",
                token_position_fn=compute_token_positions,
            )
            test_acts = _collect_probe_activations_multi_layer(
                model, tokenizer, test_data,
                probe_layers=probe_layers,
                prompt_key="prompt",
                token_position_fn=compute_token_positions,
            )

            seed_results = {"layers": {}}

            for layer_idx in probe_layers:
                X_tr = train_acts[layer_idx].astype(np.float32)
                X_te = test_acts[layer_idx].astype(np.float32)

                rule_metrics = _fit_probe("logistic_l1", X_tr, y_rule_train, X_te, y_rule_test)
                random_metrics = _fit_probe("logistic_l1", X_tr, y_random_train, X_te, y_random_test)
                surface_metrics = _fit_probe("logistic_l1", X_tr, y_surface_train, X_te, y_surface_test)
                input_metrics = _fit_probe("logistic_l1", X_tr, y_input_train, X_te, y_input_test)

                max_control = max(
                    random_metrics["test_acc"],
                    surface_metrics["test_acc"],
                    input_metrics["test_acc"],
                )
                selectivity_gap = rule_metrics["test_acc"] - max_control

                layer_result = {
                    "rule_acc": rule_metrics["test_acc"],
                    "random_acc": random_metrics["test_acc"],
                    "surface_acc": surface_metrics["test_acc"],
                    "input_acc": input_metrics["test_acc"],
                    "max_control_acc": max_control,
                    "selectivity_gap": selectivity_gap,
                    "chance": rule_metrics["chance"],
                }
                seed_results["layers"][str(layer_idx)] = layer_result

                print(f"  L{layer_idx}: rule={rule_metrics['test_acc']:.3f} "
                      f"rand={random_metrics['test_acc']:.3f} "
                      f"surf={surface_metrics['test_acc']:.3f} "
                      f"input={input_metrics['test_acc']:.3f} "
                      f"gap={selectivity_gap:.3f}", flush=True)

            # Conditional probing: residualize Layer-0 from each layer
            if 0 in train_acts and 0 in test_acts:
                print("  Running conditional probing (residualize L0)...")
                X_l0_tr = train_acts[0].astype(np.float64)
                X_l0_te = test_acts[0].astype(np.float64)

                encoder = LabelEncoder()
                y_onehot_train = encoder.fit_transform(y_rule_train).astype(np.float64)

                reg = LinearRegression()
                reg.fit(X_l0_tr, y_onehot_train)

                for layer_idx in probe_layers:
                    if layer_idx == 0:
                        continue
                    X_tr = train_acts[layer_idx].astype(np.float64)
                    X_te = test_acts[layer_idx].astype(np.float64)

                    pred_tr = reg.predict(X_l0_tr).reshape(-1, 1)
                    pred_te = reg.predict(X_l0_te).reshape(-1, 1)

                    X_aug_tr = np.hstack([X_tr, pred_tr]).astype(np.float32)
                    X_aug_te = np.hstack([X_te, pred_te]).astype(np.float32)

                    aug_metrics = _fit_probe("logistic_l1", X_aug_tr, y_rule_train, X_aug_te, y_rule_test)
                    base_acc = seed_results["layers"][str(layer_idx)]["rule_acc"]
                    cond_uplift = aug_metrics["test_acc"] - base_acc

                    seed_results["layers"][str(layer_idx)]["conditional_aug_acc"] = aug_metrics["test_acc"]
                    seed_results["layers"][str(layer_idx)]["conditional_uplift"] = cond_uplift

                    print(f"  L{layer_idx} conditional: base={base_acc:.3f} "
                          f"aug={aug_metrics['test_acc']:.3f} uplift={cond_uplift:+.3f}")

            results["seeds"][str(seed)] = seed_results

        # Aggregate across seeds
        agg_layers = {}
        for layer_idx in probe_layers:
            layer_key = str(layer_idx)
            metrics_per_seed = [
                results["seeds"][str(s)]["layers"].get(layer_key, {})
                for s in seeds
            ]
            if not metrics_per_seed or not metrics_per_seed[0]:
                continue
            agg = {}
            for key in metrics_per_seed[0]:
                vals = [m[key] for m in metrics_per_seed if key in m and m[key] is not None]
                if vals and isinstance(vals[0], (int, float)):
                    agg[key] = {"mean": float(np.mean(vals)), "per_seed": vals}
            agg_layers[layer_key] = agg
        results["aggregate"] = agg_layers
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=str, default="42,123,777",
                        help="Comma-separated seed list")
    parser.add_argument("--models", type=str, default="4b,12b",
                        help="Comma-separated model list (4b, 12b)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Reuse existing output dir for incremental runs")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    models = [m.strip() for m in args.models.split(",")]

    if args.output_dir:
        req_dir = Path(args.output_dir)
        if req_dir.is_absolute():
            output_dir = req_dir
        elif "/" in args.output_dir or "\\" in args.output_dir:
            output_dir = REPO_ROOT / req_dir
        else:
            output_dir = RESULTS_DIR / req_dir
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = RESULTS_DIR / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        seeds = [42]

    r4b = None
    r12b = None

    if "4b" in models:
        print("=" * 60)
        print("Gemma 4B probe selectivity")
        print("=" * 60)
        layers_4b = [0, 14, 22, 23] if args.smoke else [0, 5, 9, 14, 17, 20, 22, 23, 24, 26]

        r4b = run_selectivity_for_model(
            "gemma3_4b_it", DIRECTION3_4B, layers_4b, seeds,
            output_dir / "4b", smoke=args.smoke,
        )
        with open(output_dir / "4b" / "summary.json", "w", encoding="utf-8") as f:
            json.dump(r4b, f, indent=2)

    if "12b" in models:
        print("\n" + "=" * 60)
        print("Gemma 12B probe selectivity")
        print("=" * 60)
        layers_12b = [0, 17, 28, 29] if args.smoke else [0, 5, 9, 14, 17, 20, 24, 27, 28, 29, 32]

        r12b = run_selectivity_for_model(
            "gemma3_12b_it", None, layers_12b, seeds,
            output_dir / "12b", smoke=args.smoke,
        )
        with open(output_dir / "12b" / "summary.json", "w", encoding="utf-8") as f:
            json.dump(r12b, f, indent=2)

    combined = {"output_dir": str(output_dir), "seeds": seeds, "models": models}
    if r4b:
        combined["4b"] = r4b["aggregate"]
    if r12b:
        combined["12b"] = r12b["aggregate"]
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"\nAll results saved to {output_dir}")


if __name__ == "__main__":
    main()
