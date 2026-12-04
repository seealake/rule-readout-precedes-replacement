"""Formal 3-seed probe sweep at answer_onset.

Produces a dedicated formal bundle that directly supports the
readout-causality dissociation claim (§4) with 3-seed bootstrap CIs.

Layers: dense coverage across all four zones (pre-write, transition,
write-in boundary, causal saturation).

Re-uses the same split infrastructure as Direction 3 and the same
L1-LogReg probe spec as Phase B / run_core_replication.py.

Supports both 4B (34 layers, boundary L23) and 12B (48 layers,
boundary L29) via --boundary-layer and --model-label CLI args.
"""

from __future__ import annotations

import argparse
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
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    generate_disjoint_random_train_test,
)
from src.models.hf_wrapper import _get_layers, format_chat_prompt
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


DEFAULT_PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 26, 29, 33]
DEFAULT_SEEDS = [42, 123, 777]
POSITION = "answer_onset"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run formal 3-seed probe sweep")
    p.add_argument("--model-config", default="gemma3_4b_it")
    p.add_argument("--task-version", default="v2.2")
    p.add_argument("--prompt-variant", default="output")
    p.add_argument("--template-variant", default="t1_current")
    p.add_argument("--probe-layers", default=",".join(str(l) for l in DEFAULT_PROBE_LAYERS))
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--train-samples", type=int, default=1000)
    p.add_argument("--test-samples", type=int, default=90)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--boundary-layer", type=int, default=None,
                   help="Causal boundary layer for zone shading/dissociation (default: auto from model)")
    p.add_argument("--model-label", default=None,
                   help="Label for plot title, e.g. 'Gemma 12B' (default: model config name)")
    p.add_argument("--causal-ref-path", default=None,
                   help="Path to causal sweep summary.json for flip reference annotations")
    p.add_argument("--readable-threshold", type=float, default=0.317,
                   help="Threshold for 'readable' label (default: chance + 0.15 = 0.317)")
    return p.parse_args()


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[1],
        ).decode().strip()
    except Exception:
        return "unknown"


def _collect_activations(
    model,
    tokenizer,
    layers,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
) -> dict[int, tuple[list[np.ndarray], list[str]]]:
    """Collect per-layer activations at answer_onset for all samples."""
    collected: dict[int, tuple[list, list]] = {l: ([], []) for l in target_layers}

    for sample in tqdm(dataset, desc="Collecting activations", leave=False):
        tp = compute_token_positions(sample["prompt"], tokenizer)
        target_tok = tp.get("answer_start", -1)
        if target_tok < 0:
            continue

        chat = format_chat_prompt(sample["prompt"], tokenizer)
        ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)

        if target_tok >= ids.shape[1]:
            continue

        captures: dict[int, torch.Tensor] = {}

        handles = []
        for layer_idx in target_layers:
            def _make_hook(li: int):
                def _hook(module, inp, output):
                    out = output[0] if isinstance(output, tuple) else output
                    captures[li] = out[0, target_tok].detach().cpu()
                return _hook
            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(ids)
        finally:
            for h in handles:
                h.remove()

        label = sample["rule2_id"]
        for layer_idx in target_layers:
            if layer_idx in captures:
                collected[layer_idx][0].append(captures[layer_idx].float().numpy())
                collected[layer_idx][1].append(label)

    return collected


def _train_probe(X_train: np.ndarray, y_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    """Train L1-LogReg probe and return metrics."""
    le = LabelEncoder()
    y_tr = le.fit_transform(y_train)
    y_te = le.transform(y_test)

    clf = LogisticRegression(penalty="l1", solver="saga", C=0.1, max_iter=3000, tol=1e-3)
    clf.fit(X_train, y_tr)

    train_acc = float(clf.score(X_train, y_tr))
    test_acc = float(clf.score(X_test, y_te))
    n_classes = len(le.classes_)

    # Confidence: mean max-proba on test
    proba = clf.predict_proba(X_test)
    mean_max_proba = float(np.mean(np.max(proba, axis=1)))

    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_classes": n_classes,
        "chance": float(1.0 / n_classes),
        "mean_max_proba": mean_max_proba,
    }


def _run_single_seed(
    model, tokenizer, layers,
    *, seed: int, probe_layers: list[int],
    train_samples: int, test_samples: int,
    task_version: str, prompt_variant: str, template_variant: str,
    output_dir: Path,
) -> dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"  Seed {seed}")
    print(f"{'='*60}")

    # Handle small-support tasks (v2.2 support ≈ 1080) with repeat fallback
    try:
        train_data, test_data, split_meta = generate_disjoint_random_train_test(
            train_total_samples=train_samples,
            test_samples=test_samples,
            split_seed=seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
    except ValueError as exc:
        if "estimated support" not in str(exc):
            raise
        from src.datasets.ruleswitch.generator import estimate_unique_support_size
        import copy
        capacity = estimate_unique_support_size(task_version)
        unique_train = min(train_samples, capacity - test_samples)
        train_unique, test_data, split_meta = generate_disjoint_random_train_test(
            train_total_samples=unique_train,
            test_samples=test_samples,
            split_seed=seed,
            task_version=task_version,
            prompt_variant=prompt_variant,
            template_variant=template_variant,
        )
        repeat_count = train_samples - unique_train
        if repeat_count > 0:
            rng = np.random.default_rng(seed + 991)
            indices = rng.integers(0, len(train_unique), size=repeat_count)
            train_data = train_unique + [copy.deepcopy(train_unique[int(i)]) for i in indices]
        else:
            train_data = train_unique
        split_meta["mode"] = "disjoint_random_support_with_train_repeats"
        split_meta["train_unique_samples"] = unique_train
        split_meta["train_repeated_samples"] = repeat_count

    n_unique = split_meta.get("train_unique_samples", len(train_data))
    print(f"  Split: {n_unique} unique train, {split_meta.get('test_samples', len(test_data))} test")

    # Collect activations once (all layers in one forward pass per sample)
    print("  Collecting train activations...")
    train_acts = _collect_activations(model, tokenizer, layers, train_data, probe_layers)
    print("  Collecting test activations...")
    test_acts = _collect_activations(model, tokenizer, layers, test_data, probe_layers)

    per_layer = []
    for layer_idx in probe_layers:
        X_train = np.asarray(train_acts[layer_idx][0], dtype=np.float32)
        y_train = np.asarray(train_acts[layer_idx][1])
        X_test = np.asarray(test_acts[layer_idx][0], dtype=np.float32)
        y_test = np.asarray(test_acts[layer_idx][1])

        if len(X_train) < 10 or len(X_test) < 5:
            entry = {"layer": layer_idx, "test_acc": 0.0, "train_acc": 0.0,
                     "n_train": len(X_train), "n_test": len(X_test),
                     "chance": 0.0, "mean_max_proba": 0.0}
        else:
            entry = _train_probe(X_train, y_train, X_test, y_test)
            entry["layer"] = layer_idx

        num_layers = len(layers)
        entry["depth"] = float(layer_idx / max(num_layers - 1, 1))

        # Wilson CI on test_acc (treating as binomial proportion)
        n_correct = int(round(entry["test_acc"] * entry.get("n_test", test_samples)))
        w_low, w_high = wilson_score_interval(n_correct, entry.get("n_test", test_samples))
        entry["wilson95_low"] = float(w_low)
        entry["wilson95_high"] = float(w_high)

        per_layer.append(entry)
        print(f"  L{layer_idx:2d} (d={entry['depth']:.2f}): test_acc={entry['test_acc']:.3f} "
              f"[{w_low:.3f}, {w_high:.3f}], conf={entry['mean_max_proba']:.3f}")

    result = {
        "seed": seed,
        "split_meta": split_meta,
        "position": POSITION,
        "per_layer": per_layer,
    }

    seed_dir = output_dir / f"seed_{seed}"
    _save_json(seed_dir / "summary.json", result)
    return result


def _aggregate(all_seeds: list[dict[str, Any]], probe_layers: list[int]) -> dict[str, Any]:
    """Aggregate per-seed results into pooled and bootstrap statistics."""
    agg_layers = []
    for layer_idx in probe_layers:
        seed_accs = []
        seed_confs = []
        for seed_result in all_seeds:
            entry = next(e for e in seed_result["per_layer"] if e["layer"] == layer_idx)
            seed_accs.append(entry["test_acc"])
            seed_confs.append(entry["mean_max_proba"])

        boot_acc = bootstrap_confidence_interval(np.array(seed_accs), n_boot=5000)
        boot_conf = bootstrap_confidence_interval(np.array(seed_confs), n_boot=5000)

        # Pooled Wilson
        total_correct = sum(
            int(round(acc * next(e for e in sr["per_layer"] if e["layer"] == layer_idx).get("n_test", 90)))
            for acc, sr in zip(seed_accs, all_seeds)
        )
        total_n = sum(
            next(e for e in sr["per_layer"] if e["layer"] == layer_idx).get("n_test", 90)
            for sr in all_seeds
        )
        w_low, w_high = wilson_score_interval(total_correct, total_n)

        depth = next(e for e in all_seeds[0]["per_layer"] if e["layer"] == layer_idx)["depth"]

        agg_layers.append({
            "layer": layer_idx,
            "depth": depth,
            "seed_test_accs": seed_accs,
            "mean_test_acc": float(np.mean(seed_accs)),
            "bootstrap95_acc": boot_acc,
            "pooled_wilson95": {"low": float(w_low), "high": float(w_high), "n": total_n},
            "seed_mean_max_proba": seed_confs,
            "mean_mean_max_proba": float(np.mean(seed_confs)),
            "bootstrap95_conf": boot_conf,
        })

    return {"per_layer": agg_layers}


def _load_causal_ref(path: str | None) -> dict[int, float]:
    """Load causal flip reference data from a Phase A sweep summary.json."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        print(f"  Warning: causal ref path {p} does not exist, skipping")
        return {}
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    ref = {}
    for key, val in data.get("per_layer", {}).items():
        layer = val.get("layer", int(key.replace("layer_", "")))
        ref[layer] = val.get("flip_to_cf_rate", 0.0)
    return ref


def _plot(agg: dict[str, Any], output_dir: Path, *,
          num_layers: int = 34, boundary_layer: int = 23,
          model_label: str = "Gemma 4B",
          causal_ref: dict[int, float] | None = None,
          readable_threshold: float = 0.317) -> None:
    layers_data = agg["per_layer"]
    depths = [e["depth"] for e in layers_data]
    mean_accs = [e["mean_test_acc"] for e in layers_data]
    lows = [e["pooled_wilson95"]["low"] for e in layers_data]
    highs = [e["pooled_wilson95"]["high"] for e in layers_data]
    layer_labels = [e["layer"] for e in layers_data]

    fig, ax = plt.subplots(figsize=(10, 5))
    yerr = np.array([[m - l for m, l in zip(mean_accs, lows)],
                     [h - m for m, h in zip(mean_accs, highs)]])
    ax.errorbar(depths, mean_accs, yerr=yerr, fmt="o-", color="#1B4965", capsize=4, label="Test accuracy")
    ax.axhline(1.0 / 6, color="gray", linestyle=":", alpha=0.5, label="Chance (1/6)")
    ax.axhline(
        readable_threshold,
        color="#C44536",
        linestyle="--",
        alpha=0.5,
        label=f"Readable threshold ({readable_threshold:.3f})",
    )

    # Compute zone boundaries from boundary_layer and num_layers
    max_layer = num_layers - 1
    # Pre-write ends ~6 layers before boundary; transition starts there
    pre_write_end_layer = boundary_layer - 6  # e.g. 4B: 17, 12B: 23
    pre_write_end_depth = pre_write_end_layer / max_layer
    boundary_depth = boundary_layer / max_layer
    # Offset slightly for visual separation
    zone_split_1 = (pre_write_end_depth + (pre_write_end_layer - 1) / max_layer) / 2
    zone_split_2 = (boundary_depth + (boundary_layer - 1) / max_layer) / 2

    ax.axvspan(0, zone_split_1, alpha=0.05, color="blue",
               label=f"Pre-write (0-{pre_write_end_layer - 1})")
    ax.axvspan(zone_split_1, zone_split_2, alpha=0.05, color="orange",
               label=f"Transition ({pre_write_end_layer}-{boundary_layer - 1})")
    ax.axvspan(zone_split_2, 1.0, alpha=0.05, color="red",
               label=f"Causal zone ({boundary_layer}+)")

    # Mark boundary layer with vertical line
    ax.axvline(boundary_depth, color="#C44536", linestyle="-.", alpha=0.3,
               label=f"Boundary (L{boundary_layer})")

    for i, (d, acc, lbl) in enumerate(zip(depths, mean_accs, layer_labels)):
        ax.annotate(f"L{lbl}", (d, acc), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7)

    ax.set_xlabel("Relative depth")
    ax.set_ylabel("Probe test accuracy (3-seed mean)")
    ax.set_title(f"Readout-Causality Dissociation: Probe Sweep ({model_label}, answer_onset)")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(output_dir / "probe_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_hf_environment()

    probe_layers = [int(x) for x in args.probe_layers.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    ts = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"runs/probe_sweep_formal/{ts}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load causal reference data if provided
    causal_ref = _load_causal_ref(args.causal_ref_path)

    config_record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit_hash(),
        "model_config": args.model_config,
        "task_version": args.task_version,
        "prompt_variant": args.prompt_variant,
        "template_variant": args.template_variant,
        "probe_layers": probe_layers,
        "seeds": seeds,
        "train_samples": args.train_samples,
        "test_samples": args.test_samples,
        "position": POSITION,
        "probe_spec": "L1-LogReg, C=0.1, saga, max_iter=3000",
        "boundary_layer": args.boundary_layer,
        "readable_threshold": args.readable_threshold,
        "causal_ref_path": args.causal_ref_path,
    }
    _save_json(output_dir / "config.json", config_record)

    print(f"Loading model: {args.model_config}")
    model, tokenizer, model_cfg = load_model_from_config(args.model_config)
    layers = _get_layers(model)
    num_layers = len(layers)
    print(f"  {num_layers} layers, d_model={model_cfg.get('d_model', '?')}")

    # Auto-detect boundary layer if not specified
    boundary_layer = args.boundary_layer
    if boundary_layer is None:
        boundary_layer = 23 if num_layers <= 34 else 29
        print(f"  Auto-detected boundary layer: L{boundary_layer}")

    model_label = args.model_label or args.model_config.replace("_", " ").replace("gemma3", "Gemma").replace("it", "").strip()

    # Validate probe layers
    probe_layers = [l for l in probe_layers if l < num_layers]
    print(f"  Probe layers: {probe_layers}")

    all_seed_results = []
    for seed in seeds:
        result = _run_single_seed(
            model, tokenizer, layers,
            seed=seed,
            probe_layers=probe_layers,
            train_samples=args.train_samples,
            test_samples=args.test_samples,
            task_version=args.task_version,
            prompt_variant=args.prompt_variant,
            template_variant=args.template_variant,
            output_dir=output_dir,
        )
        all_seed_results.append(result)

    # Aggregate
    agg = _aggregate(all_seed_results, probe_layers)

    # Dissociation table with causal reference
    readable_thresh = args.readable_threshold
    print(f"\n{'='*80}")
    print(f"DISSOCIATION TABLE  (readable threshold = {readable_thresh:.3f})")
    print(f"{'='*80}")
    header = f"{'Layer':>6} {'Depth':>6} {'Readable':>10} {'Acc':>8} {'95% CI':>16} {'Confidence':>12}"
    if causal_ref:
        header += f" {'Causal flip':>12}"
    print(header)

    for entry in agg["per_layer"]:
        readable = entry["mean_test_acc"] > readable_thresh
        label = "YES" if readable else "no"
        ci = f"[{entry['pooled_wilson95']['low']:.3f}, {entry['pooled_wilson95']['high']:.3f}]"
        line = f"  L{entry['layer']:>3d} {entry['depth']:>6.3f}   {label:>8} {entry['mean_test_acc']:>8.3f} {ci:>16} {entry['mean_mean_max_proba']:>12.3f}"
        if causal_ref:
            flip = causal_ref.get(entry["layer"])
            line += f" {flip:>12.3f}" if flip is not None else f" {'N/A':>12}"
        # Store readable/causal labels in aggregate for summary
        entry["readable"] = readable
        entry["causal_flip_ref"] = causal_ref.get(entry["layer"])
        causal = entry.get("causal_flip_ref") is not None and entry["causal_flip_ref"] > 0.5
        entry["causal"] = causal
        print(line)

    # Save
    summary = {
        "config": config_record,
        "per_seed": all_seed_results,
        "aggregate": agg,
        "causal_reference": causal_ref if causal_ref else None,
        "boundary_layer": boundary_layer,
        "model_label": model_label,
        "readable_threshold": readable_thresh,
    }
    _save_json(output_dir / "summary.json", summary)

    # Plot
    _plot(
        agg,
        output_dir,
        num_layers=num_layers,
        boundary_layer=boundary_layer,
        model_label=model_label,
        causal_ref=causal_ref,
        readable_threshold=readable_thresh,
    )

    print(f"\nResults saved to {output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
