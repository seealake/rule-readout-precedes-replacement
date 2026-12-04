"""Gate-first cross-family replication wrapper.

This script first checks whether the candidate model can solve the core
ruleswitch task behaviorally. Only if the gate passes do we launch the
full late-boundary / rank-sweep / readout replication suite.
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

import numpy as np

from src.datasets.ruleswitch.evaluate import evaluate_batch
from src.datasets.ruleswitch.generator import generate_disjoint_random_train_test
from src.interventions.experiment_utils import generate_baseline_outputs
from src.models.model_configs import load_model_from_config
from src.runtime import configure_hf_environment


configure_hf_environment()


DEFAULT_MODEL_CHAIN = [
    "phi3_mini_4k_instruct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gate-first cross-family replication")
    parser.add_argument("--model-chain", default=",".join(DEFAULT_MODEL_CHAIN))
    parser.add_argument("--output-root", default="runs/gated_model_replication")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed-list", default="42,123,777")
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--rank-grid", default="1,2,4,8,16,32")
    parser.add_argument("--base-threshold", type=float, default=0.80)
    parser.add_argument("--cf-threshold", type=float, default=0.60)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_behavioral_gate(
    *,
    model_config_name: str,
    output_dir: Path,
    seeds: list[int],
    test_samples: int,
    batch_size: int,
) -> dict[str, Any]:
    gate_dir = output_dir / "behavioral_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    summary_path = gate_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as handle:
            return json.load(handle)

    model, tokenizer, _ = load_model_from_config(model_config_name)
    try:
        per_seed = {}
        for seed in seeds:
            # `v2.2` has estimated unique support 1080, so 1000 train + 90 test
            # would overrun the disjoint pool. Match the project's current
            # formal split convention instead.
            _, test_data, split_meta = generate_disjoint_random_train_test(
                train_total_samples=990,
                test_samples=test_samples,
                split_seed=seed,
                task_version="v2.2",
            )
            base_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=batch_size)
            cf_outputs = generate_baseline_outputs(
                model,
                tokenizer,
                test_data,
                prompt_key="cf_prompt",
                batch_size=batch_size,
            )
            base_eval = evaluate_batch(base_outputs, [sample["gold_answer"] for sample in test_data])
            cf_eval = evaluate_batch(cf_outputs, [sample["cf_answer"] for sample in test_data])
            per_seed[str(seed)] = {
                "split_meta": split_meta,
                "base_exact_match": float(base_eval["exact_match"]),
                "cf_exact_match": float(cf_eval["exact_match"]),
            }

        summary = {
            "model_config": model_config_name,
            "per_seed": per_seed,
            "mean_base_exact_match": float(np.mean([row["base_exact_match"] for row in per_seed.values()])),
            "mean_cf_exact_match": float(np.mean([row["cf_exact_match"] for row in per_seed.values()])),
        }
        _save_json(summary_path, summary)
        return summary
    finally:
        _release_model(model, tokenizer)


def _run_full_replication(
    *,
    model_config_name: str,
    output_dir: Path,
    seeds: list[int],
    batch_size: int,
    rank_grid: str,
    smoke: bool,
) -> dict[str, Any]:
    suite_dir = output_dir / "full_replication"
    suite_dir.mkdir(parents=True, exist_ok=True)
    summary_path = suite_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as handle:
            return json.load(handle)
    command = [
        sys.executable,
        "scripts/run_mistral_minimal_replication.py",
        "--model-config",
        model_config_name,
        "--output-dir",
        str(suite_dir),
        "--seed-list",
        ",".join(str(seed) for seed in seeds),
        "--batch-size",
        str(batch_size),
        "--rank-grid",
        rank_grid,
    ]
    if smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
    with open(summary_path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "args.json", vars(args))

    if args.smoke:
        args.seed_list = "42"
        args.test_samples = 24
        args.batch_size = 1
        args.rank_grid = "1,2,4"

    seeds = _parse_int_list(args.seed_list)
    attempted_runs = []
    selected_model = None
    selected_gate = None
    selected_suite = None

    for model_config_name in [item.strip() for item in args.model_chain.split(",") if item.strip()]:
        model_dir = output_dir / model_config_name
        model_dir.mkdir(parents=True, exist_ok=True)

        gate_summary = _run_behavioral_gate(
            model_config_name=model_config_name,
            output_dir=model_dir,
            seeds=seeds,
            test_samples=args.test_samples,
            batch_size=args.batch_size,
        )
        gate_passed = (
            gate_summary["mean_base_exact_match"] >= args.base_threshold
            and gate_summary["mean_cf_exact_match"] >= args.cf_threshold
        )

        run_record = {
            "model_config": model_config_name,
            "behavioral_gate": gate_summary,
            "gate_passed": bool(gate_passed),
        }

        if gate_passed:
            suite_summary = _run_full_replication(
                model_config_name=model_config_name,
                output_dir=model_dir,
                seeds=seeds,
                batch_size=args.batch_size,
                rank_grid=args.rank_grid,
                smoke=args.smoke,
            )
            run_record["full_replication"] = suite_summary
            selected_model = model_config_name
            selected_gate = gate_summary
            selected_suite = suite_summary
            attempted_runs.append(run_record)
            break

        attempted_runs.append(run_record)

    final_summary = {
        "config": {
            "model_chain": [item.strip() for item in args.model_chain.split(",") if item.strip()],
            "seed_list": seeds,
            "test_samples": args.test_samples,
            "batch_size": args.batch_size,
            "rank_grid": args.rank_grid,
            "base_threshold": args.base_threshold,
            "cf_threshold": args.cf_threshold,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "attempted_runs": attempted_runs,
        "selected_model_config": selected_model,
        "selected_behavioral_gate": selected_gate,
        "selected_full_replication": selected_suite,
    }
    _save_json(output_dir / "summary.json", final_summary)


if __name__ == "__main__":
    main()
