"""Per-head writer ablation for the canonical ruleswitch writer layers."""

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

import numpy as np
import pandas as pd
import torch

from src.datasets.ruleswitch.evaluate import evaluate_batch, parse_answer
from src.datasets.ruleswitch.generator import compute_token_positions
from src.interventions.experiment_utils import (
    _get_hook_module,
    _resolve_intervention_positions,
    collect_first_token_log_probs,
    collect_per_head_output_deltas,
    compute_gold_token_ids,
    generate_baseline_outputs,
    get_valid_output_symbols,
    greedy_decode_until_answer,
    jensen_shannon_divergence,
    kl_divergence_categorical,
    run_per_head_zero_ablation,
)
from src.models.hf_wrapper import format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_DIRECTION3_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_SEEDS = [42, 123, 777]
TARGET_LAYERS = [23, 24]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-head writer ablation on ruleswitch writer layers")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--direction3-subdir", default=DEFAULT_DIRECTION3_SUBDIR)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default="runs/per_head_ablation")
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


def _load_seed_split(direction3_subdir: Path, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    seed_dir = direction3_subdir / f"seed_{seed}"
    test_data = _load_json(seed_dir / "datasets" / "test.json")
    split_meta = _load_json(seed_dir / "split_meta.json")
    seed_summary = _load_json(seed_dir / "summary.json")
    return test_data, split_meta, seed_summary


def _metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    n_total = int(metrics.get("n_total", 0))
    flip_rate = float(metrics.get("flip_to_cf_rate", 0.0))
    flip_count = int(round(flip_rate * n_total)) if n_total > 0 else 0
    wilson_low, wilson_high = wilson_score_interval(flip_count, n_total)
    return {
        "flip_to_cf_rate": flip_rate,
        "cf_preferred_rate": float(metrics.get("cf_preferred_rate", 0.0)),
        "mean_delta_logp": float(metrics.get("mean_delta_logp", 0.0)),
        "std_delta_logp": float(metrics.get("std_delta_logp", 0.0)),
        "mean_kl_divergence": float(metrics.get("mean_kl_divergence", 0.0)),
        "mean_js_divergence": float(metrics.get("mean_js_divergence", 0.0)),
        "flip_count": flip_count,
        "n_total": n_total,
        "n_valid": int(metrics.get("n_valid", 0)),
        "wilson95_low": float(wilson_low),
        "wilson95_high": float(wilson_high),
    }


def _aggregate_rate_rows(rows: list[dict[str, Any]], *, value_key: str, bootstrap_samples: int, seed_anchor: int) -> dict[str, Any]:
    if not rows:
        return {}
    per_seed_values: dict[int, float] = {}
    pooled_numerator = 0
    pooled_denom = 0
    for row in rows:
        seed = int(row["seed"])
        value = float(row[value_key])
        per_seed_values[seed] = value
        if "flip_count" in row and "n_total" in row:
            pooled_numerator += int(row["flip_count"])
            pooled_denom += int(row["n_total"])
    seed_array = np.asarray(list(per_seed_values.values()), dtype=np.float64)
    wilson_low, wilson_high = wilson_score_interval(pooled_numerator, pooled_denom) if pooled_denom > 0 else (0.0, 0.0)
    return {
        "seed_mean": float(seed_array.mean()) if seed_array.size else 0.0,
        "seed_bootstrap95": bootstrap_confidence_interval(seed_array, n_boot=bootstrap_samples, seed=seed_anchor),
        "pooled_rate": float(pooled_numerator / pooled_denom) if pooled_denom > 0 else 0.0,
        "pooled_wilson95_low": float(wilson_low),
        "pooled_wilson95_high": float(wilson_high),
        "n_seeds": int(seed_array.size),
    }


def _run_joint_head_ablation(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    site_payloads: list[dict[str, Any]],
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    modules = {
        int(site["layer_idx"]): _get_hook_module(model, int(site["layer_idx"]), "attn_out")
        for site in site_payloads
    }
    records = []

    for sample_index, sample in enumerate(dataset):
        prompt = sample["prompt"]
        token_positions = compute_token_positions(prompt, tokenizer)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        target_positions = _resolve_intervention_positions(
            token_positions,
            seq_len,
            position_key="answer_start",
            position_mode="through_end",
            token_offsets=None,
        )
        if not target_positions:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": "missing_answer_start",
            })
            continue

        handles = []
        for site in site_payloads:
            site_deltas = site["per_head_output_deltas"][sample_index]
            ablated_heads = {int(head) for head in site.get("ablated_heads", [])}
            keep_mask = torch.ones(site_deltas.shape[1], dtype=torch.bool)
            for head_idx in ablated_heads:
                keep_mask[head_idx] = False
            active_delta = site_deltas[:, keep_mask].sum(dim=1)
            layer_idx = int(site["layer_idx"])

            def _make_hook(delta_tensor: torch.Tensor, expected_seq_len: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.shape[1] != expected_seq_len:
                        return output
                    hidden_new = hidden.clone()
                    for position in target_positions:
                        if 0 <= position < min(expected_seq_len, delta_tensor.shape[0]):
                            hidden_new[0, position] = hidden_new[0, position] + delta_tensor[position].to(
                                device=hidden.device,
                                dtype=hidden.dtype,
                            )
                    if isinstance(output, tuple):
                        return (hidden_new,) + output[1:]
                    return hidden_new
                return _hook

            handles.append(modules[layer_idx].register_forward_hook(_make_hook(active_delta, seq_len)))

        valid_symbols = get_valid_output_symbols(sample)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
                parse_fn=parse_answer,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            for handle in handles:
                handle.remove()

        parsed = parse_answer(text, valid_symbols=valid_symbols)
        parsed_base = parse_answer(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None
        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "flip_to_cf": parsed == sample["cf_answer"] and parsed != parsed_base,
            "cf_preferred": cf_logp > base_logp,
            "delta_logp": float(cf_logp - base_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    valid_records = [record for record in records if record.get("is_valid", False)]
    delta_logps = [float(record["delta_logp"]) for record in valid_records]
    kl_values = [float(record["kl_divergence"]) for record in valid_records if record.get("kl_divergence") is not None]
    js_values = [float(record["js_divergence"]) for record in valid_records if record.get("js_divergence") is not None]
    flip_rate = sum(1 for record in valid_records if record["flip_to_cf"]) / len(records) if records else 0.0
    cf_preferred_rate = sum(1 for record in valid_records if record["cf_preferred"]) / len(valid_records) if valid_records else 0.0
    return {
        "flip_to_cf_rate": float(flip_rate),
        "cf_preferred_rate": float(cf_preferred_rate),
        "mean_delta_logp": float(np.mean(delta_logps)) if delta_logps else 0.0,
        "std_delta_logp": float(np.std(delta_logps)) if delta_logps else 0.0,
        "mean_kl_divergence": float(np.mean(kl_values)) if kl_values else 0.0,
        "mean_js_divergence": float(np.mean(js_values)) if js_values else 0.0,
        "n_total": len(records),
        "n_valid": len(valid_records),
        "site_payloads": [
            {
                "layer_idx": int(site["layer_idx"]),
                "ablated_heads": [int(head) for head in site.get("ablated_heads", [])],
            }
            for site in site_payloads
        ],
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
        head_rows = []
        joint_rows = []
        per_seed = {}

        for seed in seeds:
            test_data, split_meta, seed_reference = _load_seed_split(direction3_subdir, seed)
            if args.smoke:
                test_data = test_data[:24]
            base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            cf_outputs = generate_baseline_outputs(
                model,
                tokenizer,
                test_data,
                prompt_key="cf_prompt",
                batch_size=args.batch_size,
            )
            base_eval = evaluate_batch(base_outputs, [sample["gold_answer"] for sample in test_data])
            cf_eval = evaluate_batch(cf_outputs, [sample["cf_answer"] for sample in test_data])
            baseline_log_probs = collect_first_token_log_probs(model, tokenizer, test_data, prompt_key="prompt")
            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            layer_payloads = {}
            top_heads = {}
            per_head_deltas = {}

            for layer_idx in TARGET_LAYERS:
                deltas, layout = collect_per_head_output_deltas(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    desc=f"seed {seed} L{layer_idx} per-head deltas",
                )
                per_head_deltas[layer_idx] = deltas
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

                per_head = {}
                for head_idx in range(layout["num_heads"]):
                    head_metrics = run_per_head_zero_ablation(
                        model,
                        tokenizer,
                        test_data,
                        layer_idx=layer_idx,
                        per_head_output_deltas=deltas,
                        ablated_heads=[head_idx],
                        baseline_outputs=base_outputs,
                        gold_base_ids=gold_base_ids,
                        gold_cf_ids=gold_cf_ids,
                        parse_fn=parse_answer,
                        token_position_fn=compute_token_positions,
                        baseline_log_probs=baseline_log_probs,
                    )
                    head_summary = _metric_summary(head_metrics)
                    necessity_score = float(full_summary["flip_to_cf_rate"] - head_summary["flip_to_cf_rate"])
                    head_row = {
                        "seed": int(seed),
                        "layer": int(layer_idx),
                        "head": int(head_idx),
                        "baseline_flip_to_cf_rate": float(full_summary["flip_to_cf_rate"]),
                        "ablated_flip_to_cf_rate": float(head_summary["flip_to_cf_rate"]),
                        "necessity_score": necessity_score,
                        "mean_kl_divergence": float(head_summary["mean_kl_divergence"]),
                        "mean_js_divergence": float(head_summary["mean_js_divergence"]),
                        "flip_count": int(head_summary["flip_count"]),
                        "n_total": int(head_summary["n_total"]),
                    }
                    head_rows.append(head_row)
                    per_head[f"head_{head_idx}"] = {
                        **head_summary,
                        "necessity_score": necessity_score,
                    }

                top_head_idx = max(
                    range(layout["num_heads"]),
                    key=lambda head_idx: per_head[f"head_{head_idx}"]["necessity_score"],
                )
                top_heads[layer_idx] = int(top_head_idx)
                layer_payloads[f"layer_{layer_idx}"] = {
                    "layout": layout,
                    "reference_whole_residual": seed_reference.get("whole_residual"),
                    "full_attn_delta": full_summary,
                    "per_head": per_head,
                    "top_head": {
                        "head": int(top_head_idx),
                        **per_head[f"head_{top_head_idx}"],
                    },
                }

            joint_full = _run_joint_head_ablation(
                model,
                tokenizer,
                test_data,
                site_payloads=[
                    {"layer_idx": 23, "per_head_output_deltas": per_head_deltas[23], "ablated_heads": []},
                    {"layer_idx": 24, "per_head_output_deltas": per_head_deltas[24], "ablated_heads": []},
                ],
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                baseline_log_probs=baseline_log_probs,
            )
            joint_ablated = _run_joint_head_ablation(
                model,
                tokenizer,
                test_data,
                site_payloads=[
                    {"layer_idx": 23, "per_head_output_deltas": per_head_deltas[23], "ablated_heads": [top_heads[23]]},
                    {"layer_idx": 24, "per_head_output_deltas": per_head_deltas[24], "ablated_heads": [top_heads[24]]},
                ],
                baseline_outputs=base_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                baseline_log_probs=baseline_log_probs,
            )
            joint_full_summary = _metric_summary(joint_full)
            joint_ablated_summary = _metric_summary(joint_ablated)
            joint_row = {
                "seed": int(seed),
                "layer_23_top_head": int(top_heads[23]),
                "layer_24_top_head": int(top_heads[24]),
                "baseline_flip_to_cf_rate": float(joint_full_summary["flip_to_cf_rate"]),
                "ablated_flip_to_cf_rate": float(joint_ablated_summary["flip_to_cf_rate"]),
                "necessity_score": float(joint_full_summary["flip_to_cf_rate"] - joint_ablated_summary["flip_to_cf_rate"]),
                "flip_count": int(joint_ablated_summary["flip_count"]),
                "n_total": int(joint_ablated_summary["n_total"]),
            }
            joint_rows.append(joint_row)

            seed_summary = {
                "split_meta": split_meta,
                "baseline": {
                    "base_exact_match": float(base_eval["exact_match"]),
                    "cf_exact_match": float(cf_eval["exact_match"]),
                },
                "layers": layer_payloads,
                "joint_top_pair": {
                    "full_joint": joint_full_summary,
                    "ablated_joint": joint_ablated_summary,
                    "top_pair": {
                        "layer_23": int(top_heads[23]),
                        "layer_24": int(top_heads[24]),
                    },
                    "necessity_score": float(joint_row["necessity_score"]),
                },
            }
            per_seed[str(seed)] = seed_summary
            _save_json(seed_dir / "summary.json", seed_summary)

        head_df = pd.DataFrame(head_rows)
        joint_df = pd.DataFrame(joint_rows)
        head_df.to_csv(output_dir / "per_head_rows.csv", index=False)
        joint_df.to_csv(output_dir / "joint_pair_rows.csv", index=False)

        aggregate_layers = {}
        for layer_idx in TARGET_LAYERS:
            layer_df = head_df[head_df["layer"] == layer_idx].copy()
            grouped = layer_df.groupby("head", as_index=False).agg(
                mean_necessity_score=("necessity_score", "mean"),
                std_necessity_score=("necessity_score", "std"),
                mean_ablated_flip=("ablated_flip_to_cf_rate", "mean"),
                mean_baseline_flip=("baseline_flip_to_cf_rate", "mean"),
            ).fillna({"std_necessity_score": 0.0})
            grouped = grouped.sort_values("mean_necessity_score", ascending=False)
            top_head = int(grouped.iloc[0]["head"])
            top_head_seed_values = layer_df[layer_df["head"] == top_head].to_dict(orient="records")
            aggregate_layers[f"layer_{layer_idx}"] = {
                "head_table": grouped.to_dict(orient="records"),
                "top_head_by_mean_necessity": top_head,
                "top_head_rate_summary": _aggregate_rate_rows(
                    top_head_seed_values,
                    value_key="necessity_score",
                    bootstrap_samples=args.bootstrap_samples,
                    seed_anchor=layer_idx,
                ),
                "full_attn_delta_summary": _aggregate_rate_rows(
                    layer_df.drop_duplicates(subset=["seed"])[["seed", "baseline_flip_to_cf_rate", "n_total"]]
                    .assign(flip_count=lambda df: np.rint(df["baseline_flip_to_cf_rate"] * df["n_total"]).astype(int))
                    .to_dict(orient="records"),
                    value_key="baseline_flip_to_cf_rate",
                    bootstrap_samples=args.bootstrap_samples,
                    seed_anchor=layer_idx + 100,
                ),
            }

        joint_summary = _aggregate_rate_rows(
            joint_df.assign(flip_count=lambda df: np.rint(df["ablated_flip_to_cf_rate"] * df["n_total"]).astype(int)).to_dict(orient="records"),
            value_key="necessity_score",
            bootstrap_samples=args.bootstrap_samples,
            seed_anchor=241,
        )
        summary = {
            "config": {
                "model_config": args.model_config,
                "direction3_subdir": str(direction3_subdir),
                "seed_list": seeds,
                "target_layers": TARGET_LAYERS,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "aggregate": {
                "layers": aggregate_layers,
                "joint_top_pair": {
                    "rows": joint_rows,
                    "necessity_summary": joint_summary,
                    "top_pair_mode": {
                        "layer_23": int(joint_df["layer_23_top_head"].mode().iloc[0]),
                        "layer_24": int(joint_df["layer_24_top_head"].mode().iloc[0]),
                    },
                },
            },
            "per_seed": per_seed,
            "artifacts": {
                "per_head_rows": str(output_dir / "per_head_rows.csv"),
                "joint_pair_rows": str(output_dir / "joint_pair_rows.csv"),
            },
        }
        _save_json(output_dir / "summary.json", summary)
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
