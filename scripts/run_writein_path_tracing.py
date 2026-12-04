"""Minimal write-in path tracing around layers 21/22/23.

F4: Patch or ablate nearby candidate module outputs and measure their effect on
the late layer-23 rank-2 coordinates, without expanding into head-level sweeps.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


TARGET_LAYER = 23
TRAIN_SAMPLES = 2000
TEST_SAMPLES = 90
WINDOW_START_KEY = "post_query_input"
CANDIDATES = [
    (21, "attn_out"),
    (21, "mlp_out"),
    (22, "attn_out"),
    (22, "mlp_out"),
    (23, "attn_out"),
    (23, "mlp_out"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/writein_path_tracing"),
        help="Directory for write-in path tracing outputs (defaults to runs/writein_path_tracing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from src.runtime import configure_hf_environment

    configure_hf_environment()

    from src.datasets.ruleswitch.generator import compute_token_positions, generate_dataset, generate_exhaustive_dataset
    from src.interventions.experiment_utils import cache_sequence_activations, collect_paired_token_activations, compute_pca_basis
    from src.models.hf_wrapper import _get_hook_module, format_chat_prompt, load_model

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "phase_m1_results.json"

    print("=" * 70)
    print("PHASE M1: Minimal write-in path tracing")
    print("=" * 70)

    print("\nLoading model...")
    model, tokenizer = load_model(model_id="google/gemma-3-4b-it")

    train_data = generate_dataset(n_samples=TRAIN_SAMPLES, seed=42, task_version="v2.2")
    test_data = generate_exhaustive_dataset(seed=99, task_version="v2.2")[:TEST_SAMPLES]

    print("Collecting layer-23 reference basis...")
    train_base_23, train_cf_23 = collect_paired_token_activations(
        model,
        tokenizer,
        train_data,
        layer_idx=TARGET_LAYER,
        hook_point="resid_post",
        desc_prefix="M1 train L23",
    )
    test_base_23, test_cf_23 = collect_paired_token_activations(
        model,
        tokenizer,
        test_data,
        layer_idx=TARGET_LAYER,
        hook_point="resid_post",
        desc_prefix="M1 test L23",
    )
    basis_v2 = compute_pca_basis(train_base_23, train_cf_23, rank=16)["Vt"][:2]

    base_positions = [compute_token_positions(sample["prompt"], tokenizer) for sample in test_data]
    cf_positions = [compute_token_positions(sample["cf_prompt"], tokenizer) for sample in test_data]

    results: dict[str, object] = {
        "config": {
            "target_layer": TARGET_LAYER,
            "train_samples": TRAIN_SAMPLES,
            "test_samples": TEST_SAMPLES,
            "window_start_key": WINDOW_START_KEY,
            "candidate_modules": [f"L{layer}_{hook_point}" for layer, hook_point in CANDIDATES],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "candidates": {},
        "best_patch_candidate": None,
        "best_ablation_candidate": None,
    }

    for layer_idx, hook_point in CANDIDATES:
        label = f"L{layer_idx}_{hook_point}"
        print(f"\nCandidate: {label}")
        base_sequences = cache_sequence_activations(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point=hook_point,
            prompt_key="prompt",
            desc=f"M1 base {label}",
        )

        patched_acts = _capture_target_with_candidate_intervention(
            model,
            tokenizer,
            test_data,
            target_layer=TARGET_LAYER,
            candidate_layer=layer_idx,
            candidate_hook_point=hook_point,
            mode="patch_from_base",
            source_sequences=base_sequences,
            source_positions=base_positions,
            target_positions=cf_positions,
            window_start_key=WINDOW_START_KEY,
        )
        ablated_acts = _capture_target_with_candidate_intervention(
            model,
            tokenizer,
            test_data,
            target_layer=TARGET_LAYER,
            candidate_layer=layer_idx,
            candidate_hook_point=hook_point,
            mode="zero_ablation",
            source_sequences=None,
            source_positions=base_positions,
            target_positions=cf_positions,
            window_start_key=WINDOW_START_KEY,
        )

        patch_metrics = _compute_rank2_effect_metrics(test_base_23, test_cf_23, patched_acts, basis_v2)
        ablation_metrics = _compute_rank2_effect_metrics(test_base_23, test_cf_23, ablated_acts, basis_v2)
        results["candidates"][label] = {
            "patch_from_base": patch_metrics,
            "zero_ablation": ablation_metrics,
        }

        print(
            f"  patch erasure={patch_metrics['mean_rank2_erasure']:.3f} | "
            f"ablate erasure={ablation_metrics['mean_rank2_erasure']:.3f}"
        )
        _save_json(results_path, results)

    results["best_patch_candidate"] = max(
        (
            {"candidate": label, **payload["patch_from_base"]}
            for label, payload in results["candidates"].items()
        ),
        key=lambda item: item["mean_rank2_erasure"],
    )
    results["best_ablation_candidate"] = max(
        (
            {"candidate": label, **payload["zero_ablation"]}
            for label, payload in results["candidates"].items()
        ),
        key=lambda item: item["mean_rank2_erasure"],
    )

    _save_json(results_path, results)
    _plot_candidate_summary(results, output_dir / "phase_m1_candidate_summary.png")
    print(f"\nSaved: {results_path}")
    print(f"Saved: {output_dir / 'phase_m1_candidate_summary.png'}")


def _capture_target_with_candidate_intervention(
    model,
    tokenizer,
    dataset,
    *,
    target_layer: int,
    candidate_layer: int,
    candidate_hook_point: str,
    mode: str,
    source_sequences,
    source_positions,
    target_positions,
    window_start_key: str,
) -> np.ndarray:
    from src.models.hf_wrapper import _get_hook_module, format_chat_prompt

    candidate_module = _get_hook_module(model, candidate_layer, candidate_hook_point)
    target_module = _get_hook_module(model, target_layer, "resid_post")
    activations = []

    for sample_index, sample in enumerate(dataset):
        prompt = sample["cf_prompt"]
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        target_start = target_positions[sample_index][window_start_key]
        answer_pos = target_positions[sample_index]["answer_start"]
        if target_start < 0 or answer_pos < 0:
            raise ValueError(f"Missing token landmarks for sample {sample_index}")

        captured: dict[str, torch.Tensor] = {}

        def _candidate_hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden_new = hidden.clone()

            if mode == "patch_from_base":
                source_hidden = source_sequences[sample_index].to(hidden.device, dtype=hidden.dtype)
                source_start = source_positions[sample_index][window_start_key]
                window_len = min(hidden.shape[1] - target_start, source_hidden.shape[0] - source_start)
                if window_len > 0:
                    hidden_new[0, target_start:target_start + window_len] = source_hidden[source_start:source_start + window_len]
            elif mode == "zero_ablation":
                hidden_new[0, target_start:hidden.shape[1]] = 0.0
            else:
                raise ValueError(f"Unknown intervention mode: {mode}")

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

        activations.append(captured["act"].numpy())

    return np.stack(activations, axis=0)


def _compute_rank2_effect_metrics(
    base_acts: np.ndarray,
    cf_acts: np.ndarray,
    intervened_acts: np.ndarray,
    basis_v2: np.ndarray,
) -> dict[str, float]:
    base_coords = base_acts @ basis_v2.T
    cf_coords = cf_acts @ basis_v2.T
    intervened_coords = intervened_acts @ basis_v2.T

    cf_norm = np.linalg.norm(cf_coords - base_coords, axis=1) + 1e-10
    intervened_norm = np.linalg.norm(intervened_coords - base_coords, axis=1)
    shift_from_cf = np.linalg.norm(intervened_coords - cf_coords, axis=1)

    norm_ratio = intervened_norm / cf_norm
    erasure = 1.0 - norm_ratio
    toward_base = 1.0 - np.linalg.norm(intervened_acts - base_acts, axis=1) / (
        np.linalg.norm(cf_acts - base_acts, axis=1) + 1e-10
    )

    return {
        "mean_rank2_norm_ratio": float(np.mean(norm_ratio)),
        "mean_rank2_erasure": float(np.mean(erasure)),
        "mean_shift_from_cf": float(np.mean(shift_from_cf)),
        "mean_toward_base_fraction": float(np.mean(toward_base)),
    }


def _plot_candidate_summary(results: dict[str, object], output_path: Path) -> None:
    labels = list(results["candidates"].keys())
    patch_vals = [results["candidates"][label]["patch_from_base"]["mean_rank2_erasure"] for label in labels]
    ablate_vals = [results["candidates"][label]["zero_ablation"]["mean_rank2_erasure"] for label in labels]
    shift_vals = [results["candidates"][label]["patch_from_base"]["mean_shift_from_cf"] for label in labels]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(labels))
    width = 0.35

    axes[0].bar(x - width / 2, patch_vals, width=width, color="tab:blue", label="patch from base")
    axes[0].bar(x + width / 2, ablate_vals, width=width, color="tab:red", label="zero ablation")
    axes[0].set_title("Rank-2 erasure at L23")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylabel("mean rank-2 erasure")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].bar(x, shift_vals, color="tab:purple")
    axes[1].set_title("Patch-induced L23 coord shift")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].set_ylabel("mean shift from cf coords")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_json(path: Path, payload: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


if __name__ == "__main__":
    main()
