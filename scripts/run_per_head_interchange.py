"""Per-head interchange intervention: test sufficiency of individual heads.

For each head h at a target layer, inject ONLY head h's CF-vs-base delta
(ablating all other heads). This measures whether head h's counterfactual
contribution is **sufficient** to flip the model's output — the complement
of the necessity score from per-head zero-ablation.

Reuses Direction 3 canonical splits and the same infrastructure as
run_per_head_ablation.py.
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

import numpy as np
import pandas as pd
import torch

from src.datasets.ruleswitch.evaluate import evaluate_batch, parse_answer
from src.datasets.ruleswitch.generator import compute_token_positions
from src.interventions.experiment_utils import (
    collect_first_token_log_probs,
    collect_per_head_output_deltas,
    compute_gold_token_ids,
    generate_baseline_outputs,
    run_per_head_zero_ablation,
)
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_DIRECTION3_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_SEEDS = [42, 123, 777]
TARGET_LAYERS = [23, 24]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-head interchange intervention (sufficiency test)")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--direction3-subdir", default=DEFAULT_DIRECTION3_SUBDIR)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default="runs/per_head_interchange")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.batch_size = 2
    args.bootstrap_samples = 1000


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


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
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def _load_seed_split(direction3_subdir: Path, seed: int):
    seed_dir = direction3_subdir / f"seed_{seed}"
    test_data = _load_json(seed_dir / "datasets" / "test.json")
    split_meta = _load_json(seed_dir / "split_meta.json")
    return test_data, split_meta


def _metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    n_total = int(metrics.get("n_total", 0))
    flip_rate = float(metrics.get("flip_to_cf_rate", 0.0))
    flip_count = int(round(flip_rate * n_total)) if n_total > 0 else 0
    wilson_low, wilson_high = wilson_score_interval(flip_count, n_total)
    return {
        "flip_to_cf_rate": flip_rate,
        "cf_preferred_rate": float(metrics.get("cf_preferred_rate", 0.0)),
        "mean_delta_logp": float(metrics.get("mean_delta_logp", 0.0)),
        "flip_count": flip_count,
        "n_total": n_total,
        "n_valid": int(metrics.get("n_valid", 0)),
        "wilson95_low": float(wilson_low),
        "wilson95_high": float(wilson_high),
    }


def _aggregate_rate_rows(
    rows: list[dict[str, Any]],
    *,
    value_key: str,
    bootstrap_samples: int,
    seed_anchor: int,
) -> dict[str, Any]:
    if not rows:
        return {}
    per_seed_values: dict[int, float] = {}
    pooled_numerator = 0
    pooled_denom = 0
    for row in rows:
        seed = int(row["seed"])
        per_seed_values[seed] = float(row[value_key])
        if "flip_count" in row and "n_total" in row:
            pooled_numerator += int(row["flip_count"])
            pooled_denom += int(row["n_total"])
    seed_array = np.asarray(list(per_seed_values.values()), dtype=np.float64)
    wilson_low, wilson_high = (
        wilson_score_interval(pooled_numerator, pooled_denom)
        if pooled_denom > 0
        else (0.0, 0.0)
    )
    return {
        "seed_mean": float(seed_array.mean()) if seed_array.size else 0.0,
        "seed_bootstrap95": bootstrap_confidence_interval(
            seed_array, n_boot=bootstrap_samples, seed=seed_anchor
        ),
        "pooled_rate": float(pooled_numerator / pooled_denom) if pooled_denom > 0 else 0.0,
        "pooled_wilson95_low": float(wilson_low),
        "pooled_wilson95_high": float(wilson_high),
        "n_seeds": int(seed_array.size),
    }


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    direction3_subdir = Path(args.direction3_subdir)
    seeds = _parse_int_list(args.seed_list)

    model = None
    tokenizer = None
    try:
        model, tokenizer, _config = load_model_from_config(args.model_config)
        interchange_rows: list[dict[str, Any]] = []
        per_seed: dict[str, Any] = {}

        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"  Seed {seed}")
            print(f"{'='*60}")
            test_data, split_meta = _load_seed_split(direction3_subdir, seed)
            if args.smoke:
                test_data = test_data[:24]

            base_outputs = generate_baseline_outputs(
                model, tokenizer, test_data, batch_size=args.batch_size
            )
            cf_outputs = generate_baseline_outputs(
                model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=args.batch_size
            )
            base_eval = evaluate_batch(
                base_outputs, [s["gold_answer"] for s in test_data]
            )
            cf_eval = evaluate_batch(
                cf_outputs, [s["cf_answer"] for s in test_data]
            )
            baseline_log_probs = collect_first_token_log_probs(
                model, tokenizer, test_data, prompt_key="prompt"
            )
            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            layer_results: dict[str, Any] = {}
            deltas_by_layer: dict[int, Any] = {}

            for layer_idx in TARGET_LAYERS:
                print(f"\n  Layer {layer_idx}: collecting per-head deltas...")
                deltas, layout = collect_per_head_output_deltas(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    desc=f"seed {seed} L{layer_idx} per-head deltas",
                )
                deltas_by_layer[layer_idx] = deltas
                n_heads = layout["num_heads"]
                all_heads = set(range(n_heads))

                # Full CF delta (all heads) as reference
                full_metrics = run_per_head_zero_ablation(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    per_head_output_deltas=deltas,
                    ablated_heads=[],
                    baseline_outputs=base_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                    parse_fn=parse_answer,
                    token_position_fn=compute_token_positions,
                    baseline_log_probs=baseline_log_probs,
                )
                full_summary = _metric_summary(full_metrics)

                # Per-head interchange: inject ONLY head h's delta
                per_head_results: dict[str, Any] = {}
                for head_idx in range(n_heads):
                    ablated = sorted(all_heads - {head_idx})
                    head_metrics = run_per_head_zero_ablation(
                        model,
                        tokenizer,
                        test_data,
                        layer_idx=layer_idx,
                        per_head_output_deltas=deltas,
                        ablated_heads=ablated,
                        baseline_outputs=base_outputs,
                        gold_base_ids=gold_base_ids,
                        gold_cf_ids=gold_cf_ids,
                        parse_fn=parse_answer,
                        token_position_fn=compute_token_positions,
                        baseline_log_probs=baseline_log_probs,
                    )
                    head_summary = _metric_summary(head_metrics)
                    sufficiency_score = float(head_summary["flip_to_cf_rate"])

                    interchange_rows.append({
                        "seed": int(seed),
                        "layer": int(layer_idx),
                        "head": int(head_idx),
                        "interchange_flip_to_cf_rate": sufficiency_score,
                        "interchange_cf_preferred_rate": float(head_summary["cf_preferred_rate"]),
                        "interchange_mean_delta_logp": float(head_summary["mean_delta_logp"]),
                        "full_delta_flip_to_cf_rate": float(full_summary["flip_to_cf_rate"]),
                        "flip_count": int(head_summary["flip_count"]),
                        "n_total": int(head_summary["n_total"]),
                    })
                    per_head_results[f"head_{head_idx}"] = {
                        **head_summary,
                        "sufficiency_score": sufficiency_score,
                    }
                    print(
                        f"    L{layer_idx} h{head_idx}: "
                        f"interchange flip={sufficiency_score:.3f}"
                    )

                top_head_idx = max(
                    range(n_heads),
                    key=lambda h: per_head_results[f"head_{h}"]["sufficiency_score"],
                )
                layer_results[f"layer_{layer_idx}"] = {
                    "layout": layout,
                    "full_attn_delta": full_summary,
                    "per_head": per_head_results,
                    "top_head": {
                        "head": int(top_head_idx),
                        **per_head_results[f"head_{top_head_idx}"],
                    },
                }

            # --- Step 4: Position selectivity for L23 top head ---
            top_head_l23 = layer_results["layer_23"]["top_head"]["head"]
            print(f"\n  Position selectivity for L23 h{top_head_l23}...")
            deltas_l23 = deltas_by_layer[23]
            position_modes = [
                ("through_end", "through_end", None),
                ("answer_start_only", "offsets", [0]),
                ("full_sequence", "offsets", list(range(-200, 200))),
            ]
            position_results: dict[str, Any] = {}
            all_heads_l23 = set(range(layer_results["layer_23"]["layout"]["num_heads"]))
            ablated_for_top = sorted(all_heads_l23 - {top_head_l23})

            for mode_name, position_mode, token_offsets in position_modes:
                mode_metrics = run_per_head_zero_ablation(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=23,
                    per_head_output_deltas=deltas_l23,
                    ablated_heads=ablated_for_top,
                    baseline_outputs=base_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                    parse_fn=parse_answer,
                    token_position_fn=compute_token_positions,
                    baseline_log_probs=baseline_log_probs,
                    position_mode=position_mode,
                    token_offsets=token_offsets,
                )
                mode_summary = _metric_summary(mode_metrics)
                position_results[mode_name] = mode_summary
                print(f"    {mode_name}: flip={mode_summary['flip_to_cf_rate']:.3f}")

            seed_summary = {
                "split_meta": split_meta,
                "baseline": {
                    "base_exact_match": float(base_eval["exact_match"]),
                    "cf_exact_match": float(cf_eval["exact_match"]),
                },
                "layers": layer_results,
                "position_selectivity": {
                    "target_head": int(top_head_l23),
                    "modes": position_results,
                },
            }
            per_seed[str(seed)] = seed_summary
            _save_json(seed_dir / "summary.json", seed_summary)

        # --- Aggregate across seeds ---
        interchange_df = pd.DataFrame(interchange_rows)
        interchange_df.to_csv(output_dir / "per_head_interchange_rows.csv", index=False)

        aggregate_layers: dict[str, Any] = {}
        for layer_idx in TARGET_LAYERS:
            layer_df = interchange_df[interchange_df["layer"] == layer_idx].copy()
            grouped = (
                layer_df.groupby("head", as_index=False)
                .agg(
                    mean_sufficiency=("interchange_flip_to_cf_rate", "mean"),
                    std_sufficiency=("interchange_flip_to_cf_rate", "std"),
                    mean_full_delta_flip=("full_delta_flip_to_cf_rate", "mean"),
                )
                .fillna({"std_sufficiency": 0.0})
                .sort_values("mean_sufficiency", ascending=False)
            )
            top_head = int(grouped.iloc[0]["head"])
            top_head_rows = layer_df[layer_df["head"] == top_head].to_dict(orient="records")
            aggregate_layers[f"layer_{layer_idx}"] = {
                "head_table": grouped.to_dict(orient="records"),
                "top_head_by_mean_sufficiency": top_head,
                "top_head_rate_summary": _aggregate_rate_rows(
                    top_head_rows,
                    value_key="interchange_flip_to_cf_rate",
                    bootstrap_samples=args.bootstrap_samples,
                    seed_anchor=layer_idx + 200,
                ),
            }

        summary = {
            "config": {
                "model_config": args.model_config,
                "direction3_subdir": str(direction3_subdir),
                "seed_list": seeds,
                "target_layers": TARGET_LAYERS,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "aggregate": {
                "layers": aggregate_layers,
            },
            "per_seed": per_seed,
            "artifacts": {
                "per_head_interchange_rows": str(output_dir / "per_head_interchange_rows.csv"),
            },
        }
        _save_json(output_dir / "summary.json", summary)
        print(f"\n  Results saved to {output_dir}")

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
