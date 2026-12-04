"""Dose-response alpha sweep at transition and boundary layers."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.experiment_runner_utils import (
    DEFAULT_DIRECTION3_SUBDIR,
    DEFAULT_SEEDS,
    add_wilson,
    get_git_commit,
    load_canonical_seed_split,
    parse_float_list,
    parse_int_list,
    prepare_output_dir,
    save_json,
    valid_flip_array,
)
from src.datasets.ruleswitch.evaluate import parse_answer
from src.datasets.ruleswitch.generator import compute_token_positions
from src.interventions.experiment_utils import (
    collect_paired_token_activations,
    compute_gold_token_ids,
    generate_baseline_outputs,
    run_answer_onset_delta_intervention,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_OUTPUT_ROOT = "runs/alpha_sweep"
DEFAULT_LAYERS = [22, 23]
DEFAULT_ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run alpha dose-response sweep on canonical ruleswitch")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--direction3-subdir", default=DEFAULT_DIRECTION3_SUBDIR)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--layers", default=",".join(str(layer) for layer in DEFAULT_LAYERS))
    parser.add_argument("--alphas", default=",".join(str(alpha) for alpha in DEFAULT_ALPHAS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.bootstrap_samples = 1000


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = prepare_output_dir(output_root=args.output_root, output_dir=args.output_dir)
    save_json(output_dir / "args.json", vars(args))

    direction3_subdir = Path(args.direction3_subdir)
    seeds = parse_int_list(args.seed_list)
    layers = parse_int_list(args.layers)
    alphas = parse_float_list(args.alphas)

    model = None
    tokenizer = None
    try:
        model, tokenizer, _config = load_model_from_config(args.model_config)

        all_rows: list[dict[str, float | int]] = []
        per_seed: dict[str, dict[str, object]] = {}

        for seed in seeds:
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            _train_data, test_data, split_meta, seed_context, _seed_summary = load_canonical_seed_split(direction3_subdir, seed)
            if args.smoke:
                test_data = test_data[:24]

            baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            layer_deltas: dict[int, np.ndarray] = {}
            for layer_idx in layers:
                base_acts, cf_acts = collect_paired_token_activations(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    position_key="answer_start",
                    desc_prefix=f"alpha seed {seed} L{layer_idx}",
                    token_position_fn=compute_token_positions,
                )
                layer_deltas[layer_idx] = (cf_acts - base_acts).astype(np.float32)

            seed_payload = {
                "seed": int(seed),
                "split_meta": split_meta,
                "seed_context": seed_context,
                "layers": {},
            }
            for layer_idx in layers:
                layer_results = {}
                delta = layer_deltas[layer_idx]
                for alpha in alphas:
                    metrics = run_answer_onset_delta_intervention(
                        model,
                        tokenizer,
                        test_data,
                        layer_idx=layer_idx,
                        hook_point="resid_post",
                        deltas=(float(alpha) * delta).astype(np.float32),
                        baseline_outputs=baseline_outputs,
                        gold_base_ids=gold_base_ids,
                        gold_cf_ids=gold_cf_ids,
                        parse_fn=parse_answer,
                        token_position_fn=compute_token_positions,
                        return_records=True,
                    )
                    metrics = add_wilson(metrics)
                    layer_results[f"{alpha:.1f}"] = metrics
                    all_rows.append(
                        {
                            "seed": int(seed),
                            "layer": int(layer_idx),
                            "alpha": float(alpha),
                            "flip_to_cf_rate": float(metrics["flip_to_cf_rate"]),
                            "flip_count": int(metrics["flip_count"]),
                            "n_total": int(metrics["n_total"]),
                            "wilson95_low": float(metrics["wilson95_low"]),
                            "wilson95_high": float(metrics["wilson95_high"]),
                        }
                    )
                seed_payload["layers"][str(layer_idx)] = layer_results
            per_seed[str(seed)] = seed_payload
            save_json(seed_dir / "summary.json", seed_payload)

        rows_df = pd.DataFrame(all_rows).sort_values(["seed", "layer", "alpha"])
        rows_df.to_csv(output_dir / "alpha_rows.csv", index=False)

        aggregate_rows = []
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        color_map = {22: "#6C757D", 23: "#C44536"}

        for layer_idx in layers:
            x_values = []
            y_values = []
            yerr_low = []
            yerr_high = []
            for alpha in alphas:
                pooled_binary: list[float] = []
                per_seed_rates = []
                for seed in seeds:
                    metrics = per_seed[str(seed)]["layers"][str(layer_idx)][f"{alpha:.1f}"]
                    values, _ = valid_flip_array(metrics["sample_records"])
                    pooled_binary.extend(values.astype(np.float64).tolist())
                    per_seed_rates.append(float(metrics["flip_to_cf_rate"]))
                pooled_array = np.asarray(pooled_binary, dtype=np.float64)
                bootstrap = bootstrap_confidence_interval(
                    pooled_array,
                    n_boot=args.bootstrap_samples,
                    seed=layer_idx * 100 + int(round(alpha * 10)),
                )
                mean_rate = float(np.mean(pooled_array)) if pooled_array.size else 0.0
                aggregate_rows.append(
                    {
                        "layer": int(layer_idx),
                        "alpha": float(alpha),
                        "pooled_flip_rate": mean_rate,
                        "bootstrap95_low": float(bootstrap["low"]),
                        "bootstrap95_high": float(bootstrap["high"]),
                        "seed_mean_flip_rate": float(np.mean(np.asarray(per_seed_rates, dtype=np.float64))),
                    }
                )
                x_values.append(float(alpha))
                y_values.append(mean_rate)
                yerr_low.append(mean_rate - float(bootstrap["low"]))
                yerr_high.append(float(bootstrap["high"]) - mean_rate)

            ax.errorbar(
                x_values,
                y_values,
                yerr=np.vstack([yerr_low, yerr_high]),
                fmt="o-",
                color=color_map.get(layer_idx, "#124559"),
                linewidth=1.8,
                capsize=3,
                label=f"L{layer_idx}",
            )

        ax.set_xlabel("alpha")
        ax.set_ylabel("flip_to_cf_rate")
        ax.set_title("Alpha sweep at transition and boundary layers")
        ax.set_xticks(alphas)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend()
        plt.tight_layout()
        fig_path = output_dir / "alpha_sweep.png"
        fig.savefig(fig_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        aggregate_df = pd.DataFrame(aggregate_rows).sort_values(["layer", "alpha"])
        aggregate_df.to_csv(output_dir / "aggregate_alpha_rows.csv", index=False)

        summary = {
            "config": {
                "model_config": args.model_config,
                "direction3_subdir": str(direction3_subdir),
                "seed_list": seeds,
                "layers": layers,
                "alphas": alphas,
                "git_commit": get_git_commit(repo_root),
            },
            "aggregate": {
                "rows": aggregate_rows,
                "figure_path": str(fig_path),
            },
            "per_seed": per_seed,
            "artifacts": {
                "alpha_rows": str(output_dir / "alpha_rows.csv"),
                "aggregate_alpha_rows": str(output_dir / "aggregate_alpha_rows.csv"),
                "figure": str(fig_path),
            },
        }
        save_json(output_dir / "summary.json", summary)
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
