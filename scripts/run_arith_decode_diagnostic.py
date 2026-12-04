"""Experiment C: Arithmetic decode-anomaly diagnostic.

Localizes the arith_op_switch decode anomaly (high cf_preferred_rate but
near-zero flip_to_cf_rate) across four evaluation levels:
  1. Teacher-forced first-token logit preference
  2. Restricted argmax over valid answer symbols
  3. Free greedy first generated token
  4. Full parse exact match

Also performs a tokenization/parser audit on a sample of predictions.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.arith_op_switch import evaluate as arith_eval
from src.datasets.arith_op_switch import generator as arith_gen
from src.models.hf_wrapper import format_chat_prompt, generate_text
from src.models.model_configs import load_model_from_config


RESULTS_DIR = REPO_ROOT / "runs" / "arith_decode_diagnostic"
SEEDS = [42, 123, 777]
N_TEST = 90
N_TRAIN = 500
AUDIT_N = 50


def _generate_split(seed: int) -> tuple[list[dict], list[dict]]:
    rng_train = arith_gen.generate_dataset(n_samples=N_TRAIN, seed=seed)
    rng_test = arith_gen.generate_dataset(n_samples=N_TEST, seed=seed + 10000)
    return rng_train, rng_test


@torch.no_grad()
def _first_token_logits(
    model, tokenizer, prompts: list[str]
) -> list[torch.Tensor]:
    """Run forward pass on each prompt, return logits at the generation position."""
    all_logits = []
    for prompt in prompts:
        chat = format_chat_prompt(prompt, tokenizer)
        ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
        out = model(ids)
        last_logits = out.logits[0, -1]  # (vocab_size,)
        all_logits.append(last_logits.cpu())
    return all_logits


def _restricted_argmax(logits: torch.Tensor, tokenizer, valid_symbols: set[str]) -> str:
    """Argmax restricted to tokens that decode to a valid single-digit symbol."""
    best_logit = float("-inf")
    best_sym = ""
    for sym in valid_symbols:
        tok_ids = tokenizer.encode(sym, add_special_tokens=False)
        for tid in tok_ids:
            val = logits[tid].item()
            if val > best_logit:
                best_logit = val
                best_sym = sym
    return best_sym


def run_audit(model, tokenizer, test_data: list[dict], seed: int) -> list[dict]:
    """Step 1: Tokenization + parser audit on first AUDIT_N samples."""
    prompts = [s["prompt"] for s in test_data[:AUDIT_N]]
    cf_prompts = [s["cf_prompt"] for s in test_data[:AUDIT_N]]

    base_outputs = generate_text(model, tokenizer, prompts, max_new_tokens=8)
    cf_outputs = generate_text(model, tokenizer, cf_prompts, max_new_tokens=8)

    valid_syms = arith_eval.VALID_OUTPUT_SYMBOLS
    records = []
    for i in range(AUDIT_N):
        s = test_data[i]
        base_parsed = arith_eval.parse_answer(base_outputs[i])
        cf_parsed = arith_eval.parse_answer(cf_outputs[i])
        records.append({
            "sample_id": s.get("sample_id", i),
            "post_query": s["post_query"],
            "gold_answer": s["gold_answer"],
            "cf_answer": s["cf_answer"],
            "base_raw": base_outputs[i],
            "base_parsed": base_parsed,
            "base_match": base_parsed == s["gold_answer"],
            "cf_raw": cf_outputs[i],
            "cf_parsed": cf_parsed,
            "cf_match": cf_parsed == s["cf_answer"],
            "rule1_bias": base_parsed == s["cf_answer"],
        })
    return records


def run_4step_localization(
    model, tokenizer, test_data: list[dict]
) -> dict:
    """Steps 1-4: 4-level localization on all test samples."""
    valid_syms = arith_eval.VALID_OUTPUT_SYMBOLS
    prompts = [s["prompt"] for s in test_data]

    # Step 1: Teacher-forced first-token logits
    logits_list = _first_token_logits(model, tokenizer, prompts)

    step1_cf_preferred = 0
    step2_restricted_cf = 0
    step4_base_exact = 0
    step4_cf_exact = 0
    step1_records = []

    for i, s in enumerate(test_data):
        logits = logits_list[i]
        gold_tok_ids = tokenizer.encode(s["gold_answer"], add_special_tokens=False)
        cf_tok_ids = tokenizer.encode(s["cf_answer"], add_special_tokens=False)
        gold_logp = max(logits[tid].item() for tid in gold_tok_ids)
        cf_logp = max(logits[tid].item() for tid in cf_tok_ids)

        cf_pref = cf_logp > gold_logp
        step1_cf_preferred += int(cf_pref)

        restricted = _restricted_argmax(logits, tokenizer, valid_syms)
        step2_restricted_cf += int(restricted == s["cf_answer"])

        step1_records.append({
            "gold_logp": gold_logp,
            "cf_logp": cf_logp,
            "cf_preferred": cf_pref,
            "restricted_argmax": restricted,
            "restricted_is_cf": restricted == s["cf_answer"],
            "restricted_is_gold": restricted == s["gold_answer"],
        })

    # Step 3: Free greedy first token
    first_token_outputs = generate_text(
        model, tokenizer, prompts, max_new_tokens=1
    )

    step3_flip_count = 0
    for i, s in enumerate(test_data):
        parsed = arith_eval.parse_answer(first_token_outputs[i])
        step3_flip_count += int(parsed == s["cf_answer"])

    # Step 4: Full parse (max_new_tokens=8)
    full_outputs = generate_text(model, tokenizer, prompts, max_new_tokens=8)
    for i, s in enumerate(test_data):
        base_parsed = arith_eval.parse_answer(full_outputs[i])
        step4_base_exact += int(base_parsed == s["gold_answer"])

    cf_prompts = [s["cf_prompt"] for s in test_data]
    cf_full_outputs = generate_text(model, tokenizer, cf_prompts, max_new_tokens=8)
    for i, s in enumerate(test_data):
        cf_parsed = arith_eval.parse_answer(cf_full_outputs[i])
        step4_cf_exact += int(cf_parsed == s["cf_answer"])

    n = len(test_data)
    return {
        "n": n,
        "step1_cf_preferred_rate": step1_cf_preferred / n,
        "step2_restricted_cf_rate": step2_restricted_cf / n,
        "step3_greedy_first_token_cf_rate": step3_flip_count / n,
        "step4_base_exact_match": step4_base_exact / n,
        "step4_cf_exact_match": step4_cf_exact / n,
        "per_sample_step1": step1_records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for diagnostic outputs (defaults to runs/arith_decode_diagnostic/<timestamp>).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else (RESULTS_DIR / timestamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model, tokenizer, _ = load_model_from_config("gemma3_4b_it")
    print(f"Model loaded on {model.device}")

    all_results = {"timestamp": timestamp, "seeds": {}}

    try:
        for seed in SEEDS:
            print(f"\n{'='*60}")
            print(f"Seed {seed}")
            print(f"{'='*60}")

            _, test_data = _generate_split(seed)

            # Audit (first seed only)
            if seed == SEEDS[0]:
                print(f"Running audit on {AUDIT_N} samples...")
                audit = run_audit(model, tokenizer, test_data, seed)
                audit_path = out_dir / "audit_report.json"
                with open(audit_path, "w", encoding="utf-8") as f:
                    json.dump(audit, f, indent=2, ensure_ascii=False)

                base_match_rate = sum(r["base_match"] for r in audit) / len(audit)
                rule1_bias_rate = sum(r["rule1_bias"] for r in audit) / len(audit)
                print(f"  Audit base_exact_match: {base_match_rate:.3f}")
                print(f"  Audit rule1_bias_rate: {rule1_bias_rate:.3f}")

                mismatches = [r for r in audit if not r["base_match"]]
                print(f"  Mismatches: {len(mismatches)}/{AUDIT_N}")
                for r in mismatches[:5]:
                    print(f"    query={r['post_query']} gold={r['gold_answer']} "
                          f"parsed={r['base_parsed']} raw='{r['base_raw'][:30]}' "
                          f"rule1_bias={r['rule1_bias']}")

            # 4-step localization
            print("Running 4-step localization...")
            loc = run_4step_localization(model, tokenizer, test_data)
            all_results["seeds"][str(seed)] = {
                k: v for k, v in loc.items() if k != "per_sample_step1"
            }

            print(f"  Step 1 cf_preferred_rate: {loc['step1_cf_preferred_rate']:.3f}")
            print(f"  Step 2 restricted_cf_rate: {loc['step2_restricted_cf_rate']:.3f}")
            print(f"  Step 3 greedy_first_cf_rate: {loc['step3_greedy_first_token_cf_rate']:.3f}")
            print(f"  Step 4 base_exact_match: {loc['step4_base_exact_match']:.3f}")
            print(f"  Step 4 cf_exact_match: {loc['step4_cf_exact_match']:.3f}")
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate across seeds
    agg = {}
    for key in ["step1_cf_preferred_rate", "step2_restricted_cf_rate",
                 "step3_greedy_first_token_cf_rate",
                 "step4_base_exact_match", "step4_cf_exact_match"]:
        vals = [all_results["seeds"][str(s)][key] for s in SEEDS]
        agg[key] = {"mean": float(np.mean(vals)), "per_seed": vals}

    all_results["aggregate"] = agg

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("AGGREGATE RESULTS")
    print(f"{'='*60}")
    for key, val in agg.items():
        print(f"  {key}: {val['mean']:.3f}  (per-seed: {val['per_seed']})")
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
