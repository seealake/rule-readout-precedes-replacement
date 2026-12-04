"""Language-switch dissociation: free-form generation causal experiment.

Runs the readout-causality dissociation measurement on a multi-token
free-form generation task (language switching), mirroring the ruleswitch
protocol but using language detection instead of exact match.

Steps:
  0. Behavioral gate (baseline language match rate >= 0.90)
  1. Phase A — Causal layer sweep (whole-residual patching)
  2. Phase B — Probe sweep (logistic regression on language ID)
  3. Summary + dissociation check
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
import torch
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

from src.datasets.language_switch.evaluate import detect_language, evaluate_batch
from src.datasets.language_switch.generator import (
    TARGET_LANGUAGES,
    compute_token_positions,
    generate_disjoint_random_train_test,
)
from src.interventions.experiment_utils import (
    _get_hook_module,
    collect_token_activations,
    format_chat_prompt,
)
from src.models.hf_wrapper import generate_text, load_model
from src.models.model_configs import load_model_config
from src.reporting.statistics import wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_SEEDS = [42, 123, 777]
GATE_THRESHOLD = 0.90
PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29, 33]
MAX_NEW_TOKENS = 30
READABLE_THRESHOLD = 0.15  # probe acc must exceed chance + this


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Language-switch free-form dissociation experiment")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default="runs/language_switch_dissociation")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_samples = 128
    args.test_samples = 24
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
            capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Baseline generation with language detection
# ---------------------------------------------------------------------------

def _generate_and_detect(
    model, tokenizer, dataset: list[dict[str, Any]], *, prompt_key: str = "prompt",
    batch_size: int = 4,
) -> tuple[list[str], list[str]]:
    """Generate free-form outputs and detect their language."""
    prompts = [sample[prompt_key] for sample in dataset]
    outputs = generate_text(model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size)
    detected = [detect_language(out) for out in outputs]
    return outputs, detected


# ---------------------------------------------------------------------------
# Phase A — Causal layer sweep with language detection
# ---------------------------------------------------------------------------

def _always_accept_parse(text: str, valid_symbols=None) -> str:
    """Parse function that always accepts (for multi-token generation)."""
    return text.strip() if text.strip() else ""


def _run_causal_layer_sweep(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    layers: list[int],
    baseline_outputs: list[str],
) -> dict[int, dict[str, Any]]:
    """Whole-residual patching at each layer, measuring language flip rate."""
    results: dict[int, dict[str, Any]] = {}

    for layer_idx in layers:
        print(f"    Phase A layer {layer_idx}...")
        target_module = _get_hook_module(model, layer_idx, "resid_post")

        # Collect source (CF) activations at this layer
        source_activations = []
        for sample in tqdm(test_data, desc=f"Collect CF L{layer_idx}", leave=False):
            cf_prompt = sample["cf_prompt"]
            chat_prompt = format_chat_prompt(cf_prompt, tokenizer)
            input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
            captured = {}

            def _capture_hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                captured["hidden"] = hidden[0].detach().cpu()
                return output

            handle = target_module.register_forward_hook(_capture_hook)
            try:
                with torch.no_grad():
                    model(input_ids, use_cache=False)
            finally:
                handle.remove()
            source_activations.append(captured["hidden"])

        # Patch and generate
        flip_count = 0
        cf_match_count = 0
        n_valid = 0
        records = []

        for sample_idx, sample in enumerate(tqdm(test_data, desc=f"Patch L{layer_idx}", leave=False)):
            prompt = sample["prompt"]
            tok_pos = compute_token_positions(prompt, tokenizer)
            answer_pos = tok_pos.get("answer_start", -1)
            if answer_pos < 0:
                continue

            chat_prompt = format_chat_prompt(prompt, tokenizer)
            input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
            seq_len = input_ids.shape[1]
            source_hidden = source_activations[sample_idx]

            # Patch from answer_onset to end
            patch_start = answer_pos
            source_start = answer_pos
            patch_len = min(seq_len - patch_start, source_hidden.shape[0] - source_start)
            if patch_len <= 0:
                continue

            def _make_patch_hook(src_hidden, p_start, s_start, p_len, expected_seq_len):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    # Only patch during full-sequence (prefill-equivalent) passes
                    if hidden.shape[1] != expected_seq_len:
                        return output
                    hidden_new = hidden.clone()
                    src_slice = src_hidden[s_start:s_start + p_len].to(
                        device=hidden.device, dtype=hidden.dtype
                    )
                    hidden_new[0, p_start:p_start + p_len] = src_slice
                    if isinstance(output, tuple):
                        return (hidden_new,) + output[1:]
                    return hidden_new
                return _hook

            handle = target_module.register_forward_hook(
                _make_patch_hook(source_hidden, patch_start, source_start, patch_len, seq_len)
            )
            try:
                # Manual autoregressive generation WITHOUT KV cache so the
                # hook fires on every step (full-sequence forward each time).
                generated_ids = input_ids.clone()
                for _step in range(MAX_NEW_TOKENS):
                    with torch.no_grad():
                        logits = model(generated_ids, use_cache=False).logits
                    next_id = logits[0, -1].argmax(dim=-1, keepdim=True).unsqueeze(0)
                    generated_ids = torch.cat([generated_ids, next_id], dim=1)
                    if tokenizer.eos_token_id is not None and next_id.item() == tokenizer.eos_token_id:
                        break
                text = tokenizer.decode(
                    generated_ids[0, seq_len:], skip_special_tokens=True
                )
            finally:
                handle.remove()

            detected = detect_language(text)
            baseline_detected = detect_language(baseline_outputs[sample_idx])
            target_code = sample["target_lang_code"]
            cf_code = sample["cf_lang_code"]

            is_flip = (detected == cf_code and baseline_detected == target_code)
            is_cf_match = (detected == cf_code)
            n_valid += 1
            flip_count += int(is_flip)
            cf_match_count += int(is_cf_match)
            records.append({
                "sample_idx": sample_idx,
                "detected": detected,
                "baseline_detected": baseline_detected,
                "target": target_code,
                "cf": cf_code,
                "flip": is_flip,
                "cf_match": is_cf_match,
            })

        flip_rate = flip_count / n_valid if n_valid > 0 else 0.0
        cf_match_rate = cf_match_count / n_valid if n_valid > 0 else 0.0
        wilson_low, wilson_high = wilson_score_interval(flip_count, n_valid) if n_valid > 0 else (0.0, 0.0)

        results[layer_idx] = {
            "flip_to_cf_rate": float(flip_rate),
            "cf_language_match_rate": float(cf_match_rate),
            "flip_count": flip_count,
            "n_valid": n_valid,
            "wilson95_low": float(wilson_low),
            "wilson95_high": float(wilson_high),
        }
        print(f"      L{layer_idx}: language_flip={flip_rate:.3f} ({flip_count}/{n_valid})")

    return results


# ---------------------------------------------------------------------------
# Phase B — Probe sweep
# ---------------------------------------------------------------------------

def _run_probe_sweep(
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    layers: list[int],
) -> dict[int, dict[str, Any]]:
    """Train language-ID probe at each layer, return accuracy."""
    # Encode language labels as integers
    lang_to_idx = {lang: i for i, lang in enumerate(TARGET_LANGUAGES)}
    train_labels = np.array([lang_to_idx[s["target_lang"]] for s in train_data])
    test_labels = np.array([lang_to_idx[s["target_lang"]] for s in test_data])
    n_classes = len(TARGET_LANGUAGES)
    chance = 1.0 / n_classes

    results: dict[int, dict[str, Any]] = {}
    for layer_idx in layers:
        print(f"    Phase B probe at layer {layer_idx}...")
        train_acts = collect_token_activations(
            model, tokenizer, train_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            prompt_key="prompt",
            position_key="answer_start",
            token_position_fn=compute_token_positions,
            desc=f"Train acts L{layer_idx}",
        )
        test_acts = collect_token_activations(
            model, tokenizer, test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            prompt_key="prompt",
            position_key="answer_start",
            token_position_fn=compute_token_positions,
            desc=f"Test acts L{layer_idx}",
        )

        clf = LogisticRegression(
            C=0.1, penalty="l1", solver="saga", max_iter=2000, random_state=0
        )
        clf.fit(train_acts, train_labels)
        train_acc = float(clf.score(train_acts, train_labels))
        test_acc = float(clf.score(test_acts, test_labels))
        readable = test_acc > chance + READABLE_THRESHOLD

        results[layer_idx] = {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "readable": readable,
            "chance": chance,
        }
        print(f"      L{layer_idx}: probe_acc={test_acc:.3f}, readable={readable}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))
    seeds = _parse_int_list(args.seed_list)

    model_config = load_model_config(args.model_config)
    loading = model_config.get("loading", {})
    model, tokenizer = load_model(
        model_id=model_config["hf_model_id"],
        dtype=loading.get("dtype", "bfloat16"),
        device_map=loading.get("device_map", "auto"),
        load_in_8bit=loading.get("load_in_8bit", False),
    )

    try:
        per_seed: dict[str, Any] = {}

        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"  Seed {seed}")
            print(f"{'='*60}")

            train_data, test_data, split_meta = generate_disjoint_random_train_test(
                train_total_samples=args.train_samples,
                test_samples=args.test_samples,
                split_seed=seed,
            )
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            _save_json(seed_dir / "split_meta.json", split_meta)
            _save_json(seed_dir / "datasets" / "test.json", test_data)

            # --- Step 0: Behavioral gate ---
            print("\n  Step 0: Behavioral gate...")
            base_outputs, base_detected = _generate_and_detect(
                model, tokenizer, test_data, prompt_key="prompt", batch_size=args.batch_size
            )
            cf_outputs, cf_detected = _generate_and_detect(
                model, tokenizer, test_data, prompt_key="cf_prompt", batch_size=args.batch_size
            )

            target_codes = [s["target_lang_code"] for s in test_data]
            cf_codes = [s["cf_lang_code"] for s in test_data]
            base_eval = evaluate_batch(base_outputs, target_codes)
            cf_eval = evaluate_batch(cf_outputs, cf_codes)

            gate_pass = (
                base_eval["language_match_rate"] >= GATE_THRESHOLD
                and cf_eval["language_match_rate"] >= GATE_THRESHOLD
            )
            print(f"    Base language match: {base_eval['language_match_rate']:.3f}")
            print(f"    CF language match:   {cf_eval['language_match_rate']:.3f}")
            print(f"    Gate pass: {gate_pass}")

            gate_summary = {
                "base_language_match_rate": float(base_eval["language_match_rate"]),
                "cf_language_match_rate": float(cf_eval["language_match_rate"]),
                "gate_pass": gate_pass,
                "gate_threshold": GATE_THRESHOLD,
            }

            if not gate_pass:
                print("  GATE FAILED — skipping Phase A/B for this seed")
                per_seed[str(seed)] = {
                    "split_meta": split_meta,
                    "gate": gate_summary,
                    "phase_a": None,
                    "phase_b": None,
                }
                _save_json(seed_dir / "summary.json", per_seed[str(seed)])
                continue

            # --- Phase A: Causal layer sweep ---
            print("\n  Phase A: Causal layer sweep...")
            phase_a = _run_causal_layer_sweep(
                model, tokenizer, test_data,
                layers=PROBE_LAYERS,
                baseline_outputs=base_outputs,
            )

            # Find boundary: earliest layer with flip >= 0.3
            boundary_layer = None
            for layer_idx in sorted(phase_a.keys()):
                if phase_a[layer_idx]["flip_to_cf_rate"] >= 0.30:
                    boundary_layer = layer_idx
                    break

            # --- Phase B: Probe sweep ---
            print("\n  Phase B: Probe sweep...")
            phase_b = _run_probe_sweep(
                model, tokenizer, train_data, test_data,
                layers=PROBE_LAYERS,
            )

            # Find earliest readable layer
            earliest_readable = None
            for layer_idx in sorted(phase_b.keys()):
                if phase_b[layer_idx]["readable"]:
                    earliest_readable = layer_idx
                    break

            # Dissociation check
            dissociation_confirmed = (
                earliest_readable is not None
                and boundary_layer is not None
                and earliest_readable < boundary_layer
            )

            seed_summary = {
                "split_meta": split_meta,
                "gate": gate_summary,
                "phase_a": {str(k): v for k, v in phase_a.items()},
                "phase_b": {str(k): v for k, v in phase_b.items()},
                "boundary_layer": boundary_layer,
                "earliest_readable_layer": earliest_readable,
                "dissociation_confirmed": dissociation_confirmed,
                "dissociation_band_width": (
                    (boundary_layer - earliest_readable)
                    if (boundary_layer is not None and earliest_readable is not None)
                    else None
                ),
            }
            per_seed[str(seed)] = seed_summary
            _save_json(seed_dir / "summary.json", seed_summary)

            print(f"\n  Boundary layer: {boundary_layer}")
            print(f"  Earliest readable: {earliest_readable}")
            print(f"  Dissociation confirmed: {dissociation_confirmed}")

        # --- Aggregate ---
        boundary_layers = [
            per_seed[str(s)]["boundary_layer"]
            for s in seeds
            if per_seed[str(s)].get("boundary_layer") is not None
        ]
        readable_layers = [
            per_seed[str(s)]["earliest_readable_layer"]
            for s in seeds
            if per_seed[str(s)].get("earliest_readable_layer") is not None
        ]
        dissociation_rates = [
            1.0 if per_seed[str(s)].get("dissociation_confirmed") else 0.0
            for s in seeds
        ]

        summary = {
            "config": {
                "model_config": args.model_config,
                "seed_list": seeds,
                "train_samples": args.train_samples,
                "test_samples": args.test_samples,
                "max_new_tokens": MAX_NEW_TOKENS,
                "probe_layers": PROBE_LAYERS,
                "gate_threshold": GATE_THRESHOLD,
                "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "aggregate": {
                "boundary_layer_mode": (
                    int(np.median(boundary_layers)) if boundary_layers else None
                ),
                "earliest_readable_mode": (
                    int(np.median(readable_layers)) if readable_layers else None
                ),
                "dissociation_rate": float(np.mean(dissociation_rates)),
                "n_seeds_with_gate_pass": sum(
                    1 for s in seeds if per_seed[str(s)].get("gate", {}).get("gate_pass", False)
                ),
            },
            "per_seed": per_seed,
        }
        _save_json(output_dir / "summary.json", summary)
        print(f"\n{'='*60}")
        print(f"  Results saved to {output_dir}")
        print(f"  Boundary mode: {summary['aggregate']['boundary_layer_mode']}")
        print(f"  Earliest readable mode: {summary['aggregate']['earliest_readable_mode']}")
        print(f"  Dissociation rate: {summary['aggregate']['dissociation_rate']:.1%}")
        print(f"{'='*60}")

    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
