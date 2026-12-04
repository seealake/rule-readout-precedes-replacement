"""Phrase-switch dissociation: multi-token output causal experiment.

Runs the readout-causality dissociation measurement on a multi-token
phrase-mapping ruleswitch variant, directly addressing the "single-token
output" criticism while keeping the experimental structure identical
to the canonical ruleswitch protocol.

Steps:
  0. Behavioral gate (baseline phrase match >= 0.90)
  1. Phase A — Causal layer sweep (whole-residual patching)
  2. Phase B — Probe sweep (logistic regression on rule ID)
  3. Summary + dissociation check
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

from src.datasets.phrase_switch.evaluate import evaluate_batch, parse_phrase
from src.datasets.phrase_switch.generator import (
    ALL_PHRASES,
    RULE_SETS,
    compute_token_positions,
    generate_disjoint_random_train_test,
)
from src.interventions.experiment_utils import (
    _get_hook_module,
    collect_token_activations,
    format_chat_prompt,
    greedy_decode_until_answer,
)
from src.models.hf_wrapper import generate_text
from src.models.model_configs import load_model_from_config
from src.reporting.statistics import bootstrap_confidence_interval, wilson_score_interval
from src.runtime import configure_hf_environment


configure_hf_environment()

DEFAULT_SEEDS = [42, 123, 777]
GATE_THRESHOLD = 0.90
PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29, 33]
READABLE_THRESHOLD = 0.15
MAX_NEW_TOKENS = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phrase-switch multi-token dissociation experiment")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--seed-list", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-root", default="runs/phrase_switch_dissociation")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args):
    if not args.smoke:
        return
    args.seed_list = "42"
    args.train_samples = 36
    args.test_samples = 18
    args.batch_size = 2
    args.bootstrap_samples = 1000


def _parse_int_list(csv_text):
    return [int(x.strip()) for x in csv_text.split(",") if x.strip()]


def _json_default(v):
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    return str(v)


def _save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)


def _prepare_output_dir(args):
    if args.output_dir:
        d = Path(args.output_dir)
    else:
        d = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                           cwd=Path(__file__).resolve().parents[1])
        return r.stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Phase A: Causal layer sweep
# ---------------------------------------------------------------------------

def _run_causal_layer_sweep(
    model, tokenizer, test_data, *, layers, baseline_outputs,
):
    results = {}
    for layer_idx in layers:
        print(f"    Phase A layer {layer_idx}...")
        target_module = _get_hook_module(model, layer_idx, "resid_post")

        # Collect CF activations
        source_activations = []
        for sample in tqdm(test_data, desc=f"CF L{layer_idx}", leave=False):
            cf_chat = format_chat_prompt(sample["cf_prompt"], tokenizer)
            cf_ids = tokenizer(cf_chat, return_tensors="pt")["input_ids"].to(model.device)
            captured = {}

            def _cap(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                captured["h"] = h[0].detach().cpu()
                return o

            handle = target_module.register_forward_hook(_cap)
            try:
                with torch.no_grad():
                    model(cf_ids, use_cache=False)
            finally:
                handle.remove()
            source_activations.append(captured["h"])

        # Patch and check first-token flip via logits (no generation needed)
        flip_count = 0
        n_valid = 0

        # Pre-compute first tokens for each phrase
        phrase_first_tokens = {}
        for phrase in ALL_PHRASES:
            toks = tokenizer.encode(" " + phrase, add_special_tokens=False)
            phrase_first_tokens[phrase] = toks[0] if toks else -1

        for si, sample in enumerate(tqdm(test_data, desc=f"Patch L{layer_idx}", leave=False)):
            prompt = sample["prompt"]
            tok_pos = compute_token_positions(prompt, tokenizer)
            answer_pos = tok_pos.get("answer_start", -1)
            if answer_pos < 0:
                continue

            chat_prompt = format_chat_prompt(prompt, tokenizer)
            input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
            seq_len = input_ids.shape[1]
            src = source_activations[si]
            p_start = answer_pos
            p_len = min(seq_len - p_start, src.shape[0] - p_start)
            if p_len <= 0:
                continue

            def _make_hook(src_h, ps, pl, exp_sl):
                def _hook(_m, _i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    if h.shape[1] != exp_sl:
                        return o
                    hn = h.clone()
                    hn[0, ps:ps + pl] = src_h[ps:ps + pl].to(device=h.device, dtype=h.dtype)
                    return (hn,) + o[1:] if isinstance(o, tuple) else hn
                return _hook

            # Get baseline first token
            with torch.no_grad():
                base_logits = model(input_ids, use_cache=False).logits[0, -1]
            base_first_tok = base_logits.argmax().item()

            # Get patched first token
            handle = target_module.register_forward_hook(_make_hook(src, p_start, p_len, seq_len))
            try:
                with torch.no_grad():
                    patched_logits = model(input_ids, use_cache=False).logits[0, -1]
            finally:
                handle.remove()
            patched_first_tok = patched_logits.argmax().item()

            gold_first = phrase_first_tokens.get(sample["gold_answer"], -1)
            cf_first = phrase_first_tokens.get(sample["cf_answer"], -2)
            is_flip = (patched_first_tok == cf_first and base_first_tok == gold_first)
            n_valid += 1
            flip_count += int(is_flip)

        flip_rate = flip_count / n_valid if n_valid else 0.0
        w_low, w_high = wilson_score_interval(flip_count, n_valid) if n_valid else (0.0, 0.0)
        results[layer_idx] = {
            "flip_to_cf_rate": float(flip_rate),
            "flip_count": flip_count,
            "n_valid": n_valid,
            "wilson95_low": float(w_low),
            "wilson95_high": float(w_high),
        }
        print(f"      L{layer_idx}: phrase_flip={flip_rate:.3f} ({flip_count}/{n_valid})")
    return results


# ---------------------------------------------------------------------------
# Phase B: Probe sweep
# ---------------------------------------------------------------------------

def _encode_rule_id(sample):
    """Encode the rule2 identity as an integer label."""
    for i, rs in enumerate(RULE_SETS):
        if sample["rule2"] == rs:
            return i
    return -1


def _run_probe_sweep(model, tokenizer, train_data, test_data, *, layers):
    train_labels = np.array([_encode_rule_id(s) for s in train_data])
    test_labels = np.array([_encode_rule_id(s) for s in test_data])
    n_classes = len(RULE_SETS)
    chance = 1.0 / n_classes

    results = {}
    for layer_idx in layers:
        print(f"    Phase B probe L{layer_idx}...")
        train_acts = collect_token_activations(
            model, tokenizer, train_data, layer_idx=layer_idx,
            hook_point="resid_post", prompt_key="prompt",
            position_key="answer_start", token_position_fn=compute_token_positions,
            desc=f"Train L{layer_idx}",
        )
        test_acts = collect_token_activations(
            model, tokenizer, test_data, layer_idx=layer_idx,
            hook_point="resid_post", prompt_key="prompt",
            position_key="answer_start", token_position_fn=compute_token_positions,
            desc=f"Test L{layer_idx}",
        )
        clf = LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=2000, random_state=0)
        clf.fit(train_acts, train_labels)
        test_acc = float(clf.score(test_acts, test_labels))
        readable = test_acc > chance + READABLE_THRESHOLD

        results[layer_idx] = {
            "test_acc": test_acc,
            "readable": readable,
            "chance": chance,
        }
        print(f"      L{layer_idx}: probe_acc={test_acc:.3f}, readable={readable}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))
    seeds = _parse_int_list(args.seed_list)

    model, tokenizer, _ = load_model_from_config(args.model_config)

    try:
        per_seed = {}
        for seed in seeds:
            print(f"\n{'='*60}\n  Seed {seed}\n{'='*60}")
            train_data, test_data, split_meta = generate_disjoint_random_train_test(
                train_total_samples=args.train_samples,
                test_samples=args.test_samples,
                split_seed=seed,
            )
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            _save_json(seed_dir / "split_meta.json", split_meta)

            # Step 0: behavioral gate
            print("\n  Step 0: Behavioral gate...")
            base_outputs = generate_text(
                model, tokenizer,
                [s["prompt"] for s in test_data],
                max_new_tokens=MAX_NEW_TOKENS, batch_size=args.batch_size,
            )
            cf_outputs = generate_text(
                model, tokenizer,
                [s["cf_prompt"] for s in test_data],
                max_new_tokens=MAX_NEW_TOKENS, batch_size=args.batch_size,
            )
            base_eval = evaluate_batch(base_outputs, [s["gold_answer"] for s in test_data], ALL_PHRASES)
            cf_eval = evaluate_batch(cf_outputs, [s["cf_answer"] for s in test_data], ALL_PHRASES)
            gate_pass = base_eval["exact_match"] >= GATE_THRESHOLD and cf_eval["exact_match"] >= GATE_THRESHOLD
            print(f"    Base match: {base_eval['exact_match']:.3f}")
            print(f"    CF match:   {cf_eval['exact_match']:.3f}")
            print(f"    Gate: {'PASS' if gate_pass else 'FAIL'}")

            gate_summary = {
                "base_exact_match": float(base_eval["exact_match"]),
                "cf_exact_match": float(cf_eval["exact_match"]),
                "gate_pass": gate_pass,
            }

            if not gate_pass:
                per_seed[str(seed)] = {"split_meta": split_meta, "gate": gate_summary}
                _save_json(seed_dir / "summary.json", per_seed[str(seed)])
                continue

            # Phase A
            print("\n  Phase A: Causal layer sweep...")
            phase_a = _run_causal_layer_sweep(
                model, tokenizer, test_data, layers=PROBE_LAYERS, baseline_outputs=base_outputs,
            )
            boundary = None
            for l in sorted(phase_a.keys()):
                if phase_a[l]["flip_to_cf_rate"] >= 0.30:
                    boundary = l
                    break

            # Phase B
            print("\n  Phase B: Probe sweep...")
            phase_b = _run_probe_sweep(model, tokenizer, train_data, test_data, layers=PROBE_LAYERS)
            earliest_readable = None
            for l in sorted(phase_b.keys()):
                if phase_b[l]["readable"]:
                    earliest_readable = l
                    break

            dissociation = (earliest_readable is not None and boundary is not None
                            and earliest_readable < boundary)

            seed_summary = {
                "split_meta": split_meta,
                "gate": gate_summary,
                "phase_a": {str(k): v for k, v in phase_a.items()},
                "phase_b": {str(k): v for k, v in phase_b.items()},
                "boundary_layer": boundary,
                "earliest_readable_layer": earliest_readable,
                "dissociation_confirmed": dissociation,
            }
            per_seed[str(seed)] = seed_summary
            _save_json(seed_dir / "summary.json", seed_summary)
            print(f"\n  Boundary: {boundary}, Earliest readable: {earliest_readable}")
            print(f"  Dissociation: {dissociation}")

        # Aggregate
        boundaries = [per_seed[str(s)].get("boundary_layer") for s in seeds if per_seed[str(s)].get("boundary_layer")]
        readables = [per_seed[str(s)].get("earliest_readable_layer") for s in seeds if per_seed[str(s)].get("earliest_readable_layer") is not None]
        summary = {
            "config": {
                "model_config": args.model_config, "seed_list": seeds,
                "test_samples": args.test_samples, "train_samples": args.train_samples,
                "probe_layers": PROBE_LAYERS, "git_commit": _get_git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "aggregate": {
                "boundary_mode": int(np.median(boundaries)) if boundaries else None,
                "earliest_readable_mode": int(np.median(readables)) if readables else None,
                "dissociation_rate": float(np.mean([
                    1.0 if per_seed[str(s)].get("dissociation_confirmed") else 0.0 for s in seeds
                ])),
            },
            "per_seed": per_seed,
        }
        _save_json(output_dir / "summary.json", summary)
        print(f"\n{'='*60}")
        print(f"  Results: {output_dir}")
        print(f"  Boundary: {summary['aggregate']['boundary_mode']}")
        print(f"  Readable: {summary['aggregate']['earliest_readable_mode']}")
        print(f"  Dissociation rate: {summary['aggregate']['dissociation_rate']:.0%}")
        print(f"{'='*60}")

    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
