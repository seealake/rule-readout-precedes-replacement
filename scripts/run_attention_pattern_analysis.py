"""Analyze the canonical writer head's attention pattern on ruleswitch."""

from __future__ import annotations

import argparse
import contextlib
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
from tqdm.auto import tqdm

from src.datasets.ruleswitch.evaluate import evaluate_batch, parse_answer
from src.datasets.ruleswitch.generator import compute_token_positions
from src.interventions.experiment_utils import (
    generate_baseline_outputs,
    get_valid_output_symbols,
    greedy_decode_until_answer,
)
from src.models.hf_wrapper import format_chat_prompt, load_model
from src.models.model_configs import load_model_config
from src.reporting.statistics import bootstrap_confidence_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_DIRECTION3_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_SEEDS = [42, 123, 777]
CATEGORY_ORDER = [
    "rule_definition_span",
    "switch_span",
    "pre_switch_example_answer",
    "other_prompt_tokens",
]
CATEGORY_LABELS = {
    "rule_definition_span": "Rule definition",
    "switch_span": "Switch cue",
    "pre_switch_example_answer": "Pre-switch answer",
    "other_prompt_tokens": "Other tokens",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze L23 h3 attention patterns on ruleswitch")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--direction3-subdir", default=DEFAULT_DIRECTION3_SUBDIR)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--layer-idx", type=int, default=23)
    parser.add_argument("--head-idx", type=int, default=3)
    parser.add_argument("--output-root", default="runs/attention_pattern_analysis")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.bootstrap_samples = 1000


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _json_default(value: Any) -> Any:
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


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _tokenize_with_offsets(prompt: str, tokenizer) -> tuple[str, list[tuple[int, int]], torch.Tensor, torch.Tensor]:
    text = format_chat_prompt(prompt, tokenizer)
    encoding = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
    input_ids = encoding["input_ids"]
    attention_mask = encoding.get("attention_mask")
    offsets = [tuple(pair) for pair in encoding["offset_mapping"][0].tolist()]
    return text, offsets, input_ids, attention_mask


def _token_indices_for_char_span(offsets: list[tuple[int, int]], start_char: int, end_char: int) -> list[int]:
    if start_char < 0 or end_char <= start_char:
        return []
    indices = []
    for token_idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if end <= start_char or start >= end_char:
            continue
        indices.append(token_idx)
    return indices


def _build_category_indices(prompt: str, tokenizer, sample: dict[str, Any], answer_pos: int) -> dict[str, list[int]]:
    text, offsets, _, _ = _tokenize_with_offsets(prompt, tokenizer)
    first_active_rule = text.find("Active rule: Rule 1")
    switch_start = text.rfind("Active rule: Rule 2")
    post_query_start = text.rfind("Input:")
    pre_answer_line = text.find(f"Output: {sample['pre_answer']}")
    pre_answer_start = pre_answer_line + len("Output: ") if pre_answer_line >= 0 else -1
    pre_answer_end = pre_answer_start + len(sample["pre_answer"]) if pre_answer_start >= 0 else -1

    category_sets = {
        "rule_definition_span": set(_token_indices_for_char_span(offsets, 0, first_active_rule)),
        "switch_span": set(_token_indices_for_char_span(offsets, switch_start, post_query_start)),
        "pre_switch_example_answer": set(_token_indices_for_char_span(offsets, pre_answer_start, pre_answer_end)),
    }

    source_tokens = set(range(min(answer_pos + 1, len(offsets))))
    other_tokens = source_tokens.difference(*category_sets.values())
    category_sets["other_prompt_tokens"] = other_tokens

    return {name: sorted(indices) for name, indices in category_sets.items()}


def _extract_attention_masses(
    model,
    tokenizer,
    sample: dict[str, Any],
    *,
    prompt_key: str,
    layer_idx: int,
    head_idx: int,
) -> dict[str, Any]:
    prompt = sample[prompt_key]
    _, _, input_ids, attention_mask = _tokenize_with_offsets(prompt, tokenizer)
    inputs = {"input_ids": input_ids.to(model.device)}
    if attention_mask is not None:
        inputs["attention_mask"] = attention_mask.to(model.device)
    token_positions = compute_token_positions(prompt, tokenizer)
    answer_pos = int(token_positions["answer_start"])
    category_indices = _build_category_indices(prompt, tokenizer, sample, answer_pos)
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True, use_cache=False)
    layer_attention = outputs.attentions[layer_idx][0, head_idx, answer_pos].detach().cpu().float().numpy()
    masses = {
        category: float(layer_attention[indices].sum()) if indices else 0.0
        for category, indices in category_indices.items()
    }
    masses["residual_unassigned"] = float(max(0.0, 1.0 - sum(masses[category] for category in CATEGORY_ORDER)))
    return {
        "answer_position": answer_pos,
        "category_indices": category_indices,
        "category_masses": masses,
    }


@contextlib.contextmanager
def _patched_attention_mask(module, *, head_idx: int, answer_pos: int, masked_positions: list[int]):
    try:
        from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb, repeat_kv
    except ImportError as exc:
        raise RuntimeError(
            "run_attention_pattern_analysis masking requires Gemma 3 in transformers>=4.50"
        ) from exc
    original_forward = module.forward

    def _wrapped_forward(
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, module.head_dim)

        query_states = module.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = module.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states = module.q_norm(query_states)
        key_states = module.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, module.layer_idx)

        key_states_rep = repeat_kv(key_states, module.num_key_value_groups)
        value_states_rep = repeat_kv(value_states, module.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states_rep.transpose(2, 3)) * module.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        if answer_pos < attn_weights.shape[2] and head_idx < attn_weights.shape[1]:
            valid_positions = [idx for idx in masked_positions if 0 <= idx < attn_weights.shape[3]]
            if valid_positions:
                weights = attn_weights[0, head_idx, answer_pos]
                weights[valid_positions] = 0.0
                denom = float(weights.sum().item())
                if denom > 1e-12:
                    weights = weights / denom
                else:
                    allowed = (weights > 0).float()
                    if float(allowed.sum().item()) > 0:
                        weights = allowed / allowed.sum()
                attn_weights[0, head_idx, answer_pos] = weights

        attn_output = torch.matmul(attn_weights, value_states_rep)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = module.o_proj(attn_output)
        return attn_output, attn_weights

    module.forward = _wrapped_forward
    try:
        yield
    finally:
        module.forward = original_forward


def _run_masked_accuracy(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    head_idx: int,
    category_name: str,
) -> tuple[list[str], float]:
    layer_module = model.model.language_model.layers[layer_idx].self_attn
    predictions: list[str] = []
    targets = [sample["gold_answer"] for sample in dataset]

    for sample in tqdm(dataset, desc=f"Mask {category_name}", leave=False):
        prompt = sample["prompt"]
        _, _, input_ids, _ = _tokenize_with_offsets(prompt, tokenizer)
        answer_pos = int(compute_token_positions(prompt, tokenizer)["answer_start"])
        category_indices = _build_category_indices(prompt, tokenizer, sample, answer_pos)
        valid_symbols = get_valid_output_symbols(sample)
        with _patched_attention_mask(
            layer_module,
            head_idx=head_idx,
            answer_pos=answer_pos,
            masked_positions=category_indices[category_name],
        ):
            text, _ = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids.to(model.device),
                valid_symbols=valid_symbols,
                parse_fn=parse_answer,
            )
        predictions.append(parse_answer(text, valid_symbols=valid_symbols))

    accuracy = float(np.mean([pred == target for pred, target in zip(predictions, targets)]))
    return predictions, accuracy


def _aggregate_seed_rows(rows: list[dict[str, Any]], *, value_key: str) -> pd.DataFrame:
    return pd.DataFrame(rows).groupby(["seed", "category"], as_index=False)[value_key].mean()


def _seed_bootstrap_summary(values: list[float], *, bootstrap_samples: int, seed: int) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    summary = bootstrap_confidence_interval(np.asarray(values, dtype=np.float64), n_boot=bootstrap_samples, seed=seed)
    return {
        "mean": float(summary["mean"]),
        "low": float(summary["low"]),
        "high": float(summary["high"]),
    }


def _plot_layer_a(base_df: pd.DataFrame, cf_df: pd.DataFrame, output_path: Path) -> None:
    categories = CATEGORY_ORDER
    x = np.arange(len(categories))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 5.2))

    for idx, (df, label, color, offset) in enumerate(
        [
            (base_df, "Base prompt", "#1B4965", -width / 2),
            (cf_df, "CF prompt", "#C44536", width / 2),
        ]
    ):
        means = df.groupby("category")["seed_mean"].mean().reindex(categories)
        lows = df.groupby("category")["seed_low"].mean().reindex(categories)
        highs = df.groupby("category")["seed_high"].mean().reindex(categories)
        yerr = np.vstack([
            means.to_numpy() - lows.to_numpy(),
            highs.to_numpy() - means.to_numpy(),
        ])
        ax.bar(
            x + offset,
            means.to_numpy(),
            width=width,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.88,
            yerr=yerr,
            capsize=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([CATEGORY_LABELS[name] for name in categories])
    ax.set_ylabel("Attention mass")
    ax.set_title("Layer A. Category-level L23 h3 attention at answer onset")
    ax.grid(True, alpha=0.2, axis="y")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_layer_b(diff_df: pd.DataFrame, output_path: Path) -> None:
    categories = CATEGORY_ORDER
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ordered = diff_df.set_index("category").reindex(categories)
    colors = ["#C44536" if value >= 0 else "#1B4965" for value in ordered["seed_mean"].to_numpy()]
    yerr = np.vstack([
        ordered["seed_mean"].to_numpy() - ordered["seed_low"].to_numpy(),
        ordered["seed_high"].to_numpy() - ordered["seed_mean"].to_numpy(),
    ])
    ax.bar(
        np.arange(len(categories)),
        ordered["seed_mean"].to_numpy(),
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        yerr=yerr,
        capsize=4,
    )
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels([CATEGORY_LABELS[name] for name in categories])
    ax.set_ylabel("CF - base attention mass")
    ax.set_title("Layer B. Counterfactual attention difference")
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_layer_c(mask_df: pd.DataFrame, baseline_accuracy: float, output_path: Path) -> None:
    categories = [name for name in CATEGORY_ORDER if name != "other_prompt_tokens"]
    ordered = mask_df.set_index("category").reindex(categories)
    yerr = np.vstack([
        ordered["seed_mean"].to_numpy() - ordered["seed_low"].to_numpy(),
        ordered["seed_high"].to_numpy() - ordered["seed_mean"].to_numpy(),
    ])
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.bar(
        np.arange(len(categories)),
        ordered["seed_mean"].to_numpy(),
        color="#6C9A8B",
        edgecolor="black",
        linewidth=0.5,
        yerr=yerr,
        capsize=4,
    )
    ax.axhline(baseline_accuracy, color="#C44536", linestyle="--", linewidth=1.4, label=f"baseline = {baseline_accuracy:.3f}")
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels([CATEGORY_LABELS[name] for name in categories])
    ax.set_ylabel("Masked exact-match accuracy")
    ax.set_title("Layer C. Targeted masking sanity check")
    ax.grid(True, alpha=0.2, axis="y")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    seeds = _parse_int_list(args.seed_list)
    direction3_subdir = Path(args.direction3_subdir)

    model_config = load_model_config(args.model_config)
    loading = model_config.get("loading", {})
    model, tokenizer = load_model(
        model_id=model_config["hf_model_id"],
        dtype=loading.get("dtype", "bfloat16"),
        device_map=loading.get("device_map", "auto"),
        load_in_8bit=loading.get("load_in_8bit", False),
        attn_implementation="eager",
    )

    try:
        base_rows: list[dict[str, Any]] = []
        cf_rows: list[dict[str, Any]] = []
        diff_rows: list[dict[str, Any]] = []
        mask_rows: list[dict[str, Any]] = []
        per_seed_summary: dict[str, Any] = {}
        baseline_seed_accs: list[float] = []

        for seed in seeds:
            seed_dir = direction3_subdir / f"seed_{seed}"
            test_data = _load_json(seed_dir / "datasets" / "test.json")
            if args.smoke:
                test_data = test_data[:24]
            split_meta = _load_json(seed_dir / "split_meta.json")

            seed_base_values = {category: [] for category in CATEGORY_ORDER}
            seed_cf_values = {category: [] for category in CATEGORY_ORDER}
            seed_diff_values = {category: [] for category in CATEGORY_ORDER}

            for sample in tqdm(test_data, desc=f"Seed {seed} attention", leave=False):
                base_record = _extract_attention_masses(
                    model,
                    tokenizer,
                    sample,
                    prompt_key="prompt",
                    layer_idx=args.layer_idx,
                    head_idx=args.head_idx,
                )
                cf_record = _extract_attention_masses(
                    model,
                    tokenizer,
                    sample,
                    prompt_key="cf_prompt",
                    layer_idx=args.layer_idx,
                    head_idx=args.head_idx,
                )
                for category in CATEGORY_ORDER:
                    base_mass = float(base_record["category_masses"][category])
                    cf_mass = float(cf_record["category_masses"][category])
                    seed_base_values[category].append(base_mass)
                    seed_cf_values[category].append(cf_mass)
                    seed_diff_values[category].append(cf_mass - base_mass)

            for category in CATEGORY_ORDER:
                base_rows.append(
                    {
                        "seed": int(seed),
                        "category": category,
                        "attention_mass": float(np.mean(seed_base_values[category])),
                    }
                )
                cf_rows.append(
                    {
                        "seed": int(seed),
                        "category": category,
                        "attention_mass": float(np.mean(seed_cf_values[category])),
                    }
                )
                diff_rows.append(
                    {
                        "seed": int(seed),
                        "category": category,
                        "attention_mass_diff": float(np.mean(seed_diff_values[category])),
                    }
                )

            baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=2)
            baseline_eval = evaluate_batch(
                baseline_outputs,
                [sample["gold_answer"] for sample in test_data],
                valid_symbols=get_valid_output_symbols(test_data[0]),
            )
            baseline_accuracy = float(baseline_eval["exact_match"])
            baseline_seed_accs.append(baseline_accuracy)

            seed_mask_summary = {}
            for category in [name for name in CATEGORY_ORDER if name != "other_prompt_tokens"]:
                _, masked_accuracy = _run_masked_accuracy(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=args.layer_idx,
                    head_idx=args.head_idx,
                    category_name=category,
                )
                mask_rows.append(
                    {
                        "seed": int(seed),
                        "category": category,
                        "masked_accuracy": masked_accuracy,
                        "accuracy_drop": baseline_accuracy - masked_accuracy,
                    }
                )
                seed_mask_summary[category] = {
                    "masked_accuracy": masked_accuracy,
                    "accuracy_drop": baseline_accuracy - masked_accuracy,
                }

            per_seed_summary[str(seed)] = {
                "split_meta": split_meta,
                "baseline_accuracy": baseline_accuracy,
                "base_category_means": {category: float(np.mean(seed_base_values[category])) for category in CATEGORY_ORDER},
                "cf_category_means": {category: float(np.mean(seed_cf_values[category])) for category in CATEGORY_ORDER},
                "diff_category_means": {category: float(np.mean(seed_diff_values[category])) for category in CATEGORY_ORDER},
                "masking": seed_mask_summary,
            }

        base_df = _aggregate_seed_rows(base_rows, value_key="attention_mass")
        cf_df = _aggregate_seed_rows(cf_rows, value_key="attention_mass")
        diff_df = _aggregate_seed_rows(diff_rows, value_key="attention_mass_diff")
        mask_df = pd.DataFrame(mask_rows).groupby(["seed", "category"], as_index=False)[["masked_accuracy", "accuracy_drop"]].mean()

        base_df.to_csv(output_dir / "base_category_rows.csv", index=False)
        cf_df.to_csv(output_dir / "cf_category_rows.csv", index=False)
        diff_df.to_csv(output_dir / "difference_rows.csv", index=False)
        mask_df.to_csv(output_dir / "masking_rows.csv", index=False)

        base_summary_rows = []
        cf_summary_rows = []
        diff_summary_rows = []
        mask_summary_rows = []
        for category in CATEGORY_ORDER:
            base_values = base_df.loc[base_df["category"] == category, "attention_mass"].tolist()
            cf_values = cf_df.loc[cf_df["category"] == category, "attention_mass"].tolist()
            diff_values = diff_df.loc[diff_df["category"] == category, "attention_mass_diff"].tolist()
            base_ci = _seed_bootstrap_summary(base_values, bootstrap_samples=args.bootstrap_samples, seed=11)
            cf_ci = _seed_bootstrap_summary(cf_values, bootstrap_samples=args.bootstrap_samples, seed=13)
            diff_ci = _seed_bootstrap_summary(diff_values, bootstrap_samples=args.bootstrap_samples, seed=17)
            base_summary_rows.append({"category": category, "seed_mean": base_ci["mean"], "seed_low": base_ci["low"], "seed_high": base_ci["high"]})
            cf_summary_rows.append({"category": category, "seed_mean": cf_ci["mean"], "seed_low": cf_ci["low"], "seed_high": cf_ci["high"]})
            diff_summary_rows.append({"category": category, "seed_mean": diff_ci["mean"], "seed_low": diff_ci["low"], "seed_high": diff_ci["high"]})

        for category in [name for name in CATEGORY_ORDER if name != "other_prompt_tokens"]:
            values = mask_df.loc[mask_df["category"] == category, "masked_accuracy"].tolist()
            ci = _seed_bootstrap_summary(values, bootstrap_samples=args.bootstrap_samples, seed=19)
            mask_summary_rows.append({"category": category, "seed_mean": ci["mean"], "seed_low": ci["low"], "seed_high": ci["high"]})

        base_summary_df = pd.DataFrame(base_summary_rows)
        cf_summary_df = pd.DataFrame(cf_summary_rows)
        diff_summary_df = pd.DataFrame(diff_summary_rows)
        mask_summary_df = pd.DataFrame(mask_summary_rows)

        _plot_layer_a(base_summary_df, cf_summary_df, output_dir / "layer_a_category_attention.png")
        _plot_layer_b(diff_summary_df, output_dir / "layer_b_counterfactual_difference.png")
        baseline_acc_ci = _seed_bootstrap_summary(baseline_seed_accs, bootstrap_samples=args.bootstrap_samples, seed=23)
        _plot_layer_c(mask_summary_df, baseline_acc_ci["mean"], output_dir / "layer_c_masking_sanity_check.png")

        summary = {
            "config": {
                "model_config": args.model_config,
                "direction3_subdir": str(direction3_subdir),
                "seeds": seeds,
                "layer_idx": args.layer_idx,
                "head_idx": args.head_idx,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "attn_implementation": "eager",
            },
            "per_seed": per_seed_summary,
            "aggregate": {
                "baseline_accuracy": baseline_acc_ci,
                "layer_a_base": {row["category"]: row for row in base_summary_rows},
                "layer_a_cf": {row["category"]: row for row in cf_summary_rows},
                "layer_b_difference": {row["category"]: row for row in diff_summary_rows},
                "layer_c_masking": {row["category"]: row for row in mask_summary_rows},
            },
        }
        _save_json(output_dir / "summary.json", summary)
    finally:
        _release_model(model, tokenizer)


if __name__ == "__main__":
    main()
