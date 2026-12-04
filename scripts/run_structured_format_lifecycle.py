"""Structured format switching lifecycle hypothesis test.

This runner implements the naturalistic JSON↔YAML lifecycle experiment for
Gemma 3 4B-IT. It keeps the end-to-end baseline evaluation fully structured
and schema-checked, while using the first format-discriminative output token
for intervention-time causal metrics so that layer sweeps remain tractable.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from scipy.linalg import subspace_angles
from tqdm import tqdm

from src.datasets.structswitch.evaluate import evaluate_batch
from src.datasets.structswitch.generator import compute_token_positions, generate_structswitch_split
from src.models.hf_wrapper import _get_layers, format_chat_prompt, generate_text
from src.models.model_configs import load_model_from_config
from src.runtime import configure_hf_environment


configure_hf_environment()

DEFAULT_PHASE_A_LAYERS = list(range(16, 34))
DEFAULT_FORMATION_LAYERS = list(range(34))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the structured-format lifecycle experiment")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--output-root", default="runs/structured_format_lifecycle")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--steps", nargs="+", default=["0", "1", "2", "3", "4", "5"])
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=90)
    parser.add_argument("--support-per-schema", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--field-mode", default="full", choices=["full", "reduced"])
    parser.add_argument("--allow-reduced-fallback", action="store_true")
    parser.add_argument("--baseline-target", type=float, default=0.90)
    parser.add_argument("--baseline-hard-floor", type=float, default=0.70)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens-baseline", type=int, default=96)
    parser.add_argument("--phase-a-layers", nargs="+", type=int, default=DEFAULT_PHASE_A_LAYERS)
    parser.add_argument("--formation-layers", nargs="+", type=int, default=DEFAULT_FORMATION_LAYERS)
    parser.add_argument("--pre-boundary-threshold", type=float, default=0.05)
    parser.add_argument("--jump-threshold", type=float, default=0.50)
    parser.add_argument("--decay-threshold", type=float, default=0.50)
    parser.add_argument("--forward-span", type=int, default=3)
    parser.add_argument("--synthetic-phase3-root", default="results/phase3_diagnostics")
    parser.add_argument("--synthetic-phase6-root", default="results/phase6_diagnostics")
    return parser.parse_args()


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


def _load_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    return _load_json(path)


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.output_root) / time.strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ordered_unique(values: list[int]) -> list[int]:
    seen = set()
    ordered = []
    for value in values:
        if value in seen:
            continue
        ordered.append(value)
        seen.add(value)
    return ordered


def _first_token_id(tokenizer, text: str) -> int:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return int(token_ids[0]) if token_ids else -1


def _token_text(tokenizer, token_id: int) -> str:
    if token_id < 0:
        return ""
    return tokenizer.decode([token_id], skip_special_tokens=True)


def _deep_get(payload: dict[str, Any] | None, path: list[str], default: Any = None) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _latest_child_dir(path: Path) -> Path | None:
    if not path.exists():
        return None
    children = [child for child in path.iterdir() if child.is_dir()]
    if not children:
        return None
    return max(children, key=lambda child: child.stat().st_mtime)


def _z_value(confidence: float = 0.95) -> float:
    if confidence != 0.95:
        raise ValueError("Only 95% Wilson intervals are supported in this runner")
    return 1.959963984540054


def _wilson_interval(successes: int, total: int, confidence: float = 0.95) -> dict[str, float]:
    if total <= 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    z = _z_value(confidence)
    phat = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (phat + (z ** 2) / (2 * total)) / denom
    radius = z * math.sqrt((phat * (1.0 - phat) / total) + (z ** 2) / (4 * total ** 2)) / denom
    return {"mean": phat, "low": max(0.0, center - radius), "high": min(1.0, center + radius)}


def _build_intervention_eval_context(tokenizer, dataset: list[dict[str, Any]]) -> dict[str, Any]:
    gold_base_ids = [_first_token_id(tokenizer, sample["gold_answer"]) for sample in dataset]
    gold_cf_ids = [_first_token_id(tokenizer, sample["cf_answer"]) for sample in dataset]
    return {
        "gold_base_ids": gold_base_ids,
        "gold_cf_ids": gold_cf_ids,
        "gold_base_tokens": [_token_text(tokenizer, token_id) for token_id in gold_base_ids],
        "gold_cf_tokens": [_token_text(tokenizer, token_id) for token_id in gold_cf_ids],
    }


@torch.no_grad()
def _next_token_logits(model, tokenizer, prompt: str) -> tuple[int, torch.Tensor]:
    chat_prompt = format_chat_prompt(prompt, tokenizer)
    input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
    outputs = model(input_ids)
    logits = outputs.logits[0, -1].detach().cpu().float()
    return int(torch.argmax(logits).item()), torch.nn.functional.log_softmax(logits, dim=-1)


def _collect_first_token_baseline(model, tokenizer, dataset: list[dict[str, Any]], *, prompt_key: str) -> list[dict[str, Any]]:
    rows = []
    for sample in tqdm(dataset, desc=f"Baseline first-token {prompt_key}", leave=False):
        pred_token_id, log_probs = _next_token_logits(model, tokenizer, sample[prompt_key])
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "pred_token_id": pred_token_id,
                "pred_token_text": _token_text(tokenizer, pred_token_id),
                "log_probs": log_probs,
            }
        )
    return rows


def _cache_answer_window_sequences(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
    *,
    prompt_key: str,
    desc: str,
) -> dict[int, dict[int, torch.Tensor]]:
    layers = _get_layers(model)
    cache: dict[int, dict[int, torch.Tensor]] = {}

    for sample_index, sample in enumerate(tqdm(dataset, desc=desc, leave=False)):
        prompt = sample[prompt_key]
        token_positions = compute_token_positions(prompt, tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            raise ValueError(f"Missing answer_start for sample_id={sample['sample_id']}")

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        captured: dict[int, torch.Tensor] = {}
        handles = []

        for layer_idx in target_layers:
            def _make_hook(index: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[index] = hidden[0, answer_pos:seq_len].detach().cpu().float()
                return _hook
            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for handle in handles:
                handle.remove()

        cache[sample_index] = captured

    return cache


def _subspace_overlap(basis_a: np.ndarray, basis_b: np.ndarray, rank: int) -> dict[str, Any]:
    a = basis_a[:rank].T
    b = basis_b[:rank].T
    angles = np.degrees(subspace_angles(a, b))
    cosines = np.cos(np.radians(angles))
    return {
        "rank": rank,
        "principal_angles_deg": angles.tolist(),
        "canonical_cosines": cosines.tolist(),
        "mean_cosine_sq": float(np.mean(cosines ** 2)),
    }


def _compute_pca_basis(base_acts: np.ndarray, cf_acts: np.ndarray, rank: int = 2) -> dict[str, Any]:
    deltas = cf_acts - base_acts
    _, singular_values, vt = np.linalg.svd(deltas, full_matrices=False)
    total = float(np.sum(singular_values ** 2))
    explained = []
    if total > 0:
        cumulative = np.cumsum(singular_values ** 2)
        explained = (cumulative[:rank] / total).tolist()
    return {
        "Vt": vt[:rank].astype(np.float32),
        "singular_values": singular_values[:rank].tolist(),
        "explained_variance": explained,
    }


def _project_rank_delta(true_diff: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return ((true_diff @ basis.T) @ basis).astype(np.float32)


def _compute_boundary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sorted_rows = sorted(rows, key=lambda row: row["layer"])
    if len(sorted_rows) == 1:
        only = sorted_rows[0]
        return {
            "boundary_layer": only["layer"],
            "best_layer": only["layer"],
            "largest_jump": {"from_layer": None, "to_layer": only["layer"], "delta_flip": 0.0},
        }

    best_row = max(sorted_rows, key=lambda row: (row["flip_to_cf_rate"], -row["layer"]))
    largest_jump = {"from_layer": None, "to_layer": None, "delta_flip": float("-inf")}
    for previous, current in zip(sorted_rows[:-1], sorted_rows[1:]):
        delta = float(current["flip_to_cf_rate"] - previous["flip_to_cf_rate"])
        if delta > largest_jump["delta_flip"]:
            largest_jump = {
                "from_layer": int(previous["layer"]),
                "to_layer": int(current["layer"]),
                "delta_flip": delta,
            }
    boundary_layer = int(largest_jump["to_layer"]) if largest_jump["to_layer"] is not None else int(best_row["layer"])
    return {
        "boundary_layer": boundary_layer,
        "best_layer": int(best_row["layer"]),
        "largest_jump": largest_jump,
    }


def _collect_layerwise_token_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    target_layers: list[int],
    *,
    prompt_key: str,
    batch_size: int,
    desc: str,
) -> dict[int, np.ndarray]:
    if getattr(tokenizer, "padding_side", "right") != "right":
        raise ValueError(f"Expected right padding_side for answer_start alignment, got {tokenizer.padding_side!r}")
    layers = _get_layers(model)
    collected: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in target_layers}

    for start in tqdm(range(0, len(dataset), batch_size), desc=desc, leave=False):
        batch_samples = dataset[start : start + batch_size]
        chat_prompts = []
        target_positions = []
        for sample in batch_samples:
            chat_prompts.append(format_chat_prompt(sample[prompt_key], tokenizer))
            token_positions = compute_token_positions(sample[prompt_key], tokenizer)
            target_positions.append(token_positions.get("answer_start", -1))
        if min(target_positions) < 0:
            raise ValueError("Missing answer_start in batch collection")

        inputs = tokenizer(chat_prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        captured: dict[int, np.ndarray] = {}
        handles = []

        for layer_idx in target_layers:
            def _make_hook(index: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    vectors = []
                    for batch_index, token_pos in enumerate(target_positions):
                        vectors.append(hidden[batch_index, token_pos].detach().cpu().float().numpy())
                    captured[index] = np.stack(vectors, axis=0)
                return _hook
            handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))

        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

        for layer_idx, batch_vectors in captured.items():
            collected[layer_idx].append(batch_vectors)

    return {layer_idx: np.concatenate(chunks, axis=0) for layer_idx, chunks in collected.items()}


def _run_one_step_window_patch(
    model,
    tokenizer,
    layer_module,
    sample: dict[str, Any],
    source_window: torch.Tensor,
    *,
    gold_base_id: int,
    gold_cf_id: int,
) -> dict[str, Any]:
    prompt = sample["prompt"]
    token_positions = compute_token_positions(prompt, tokenizer)
    answer_pos = token_positions.get("answer_start", -1)
    if answer_pos < 0:
        return {"is_valid": False, "invalid_reason": "missing_answer_start"}

    chat_prompt = format_chat_prompt(prompt, tokenizer)
    input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
    seq_len = input_ids.shape[1]
    window_len = min(seq_len - answer_pos, source_window.shape[0])
    if window_len <= 0:
        return {"is_valid": False, "invalid_reason": "empty_window"}

    def _hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden_new = hidden.clone()
        replacement = source_window[:window_len].to(hidden.device, dtype=hidden.dtype)
        hidden_new[0, answer_pos : answer_pos + window_len] = replacement
        if isinstance(output, tuple):
            return (hidden_new,) + output[1:]
        return hidden_new

    handle = layer_module.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            outputs = model(input_ids)
        log_probs = torch.nn.functional.log_softmax(outputs.logits[0, -1].detach().cpu().float(), dim=-1)
    finally:
        handle.remove()

    pred_token_id = int(torch.argmax(log_probs).item())
    base_logp = float(log_probs[gold_base_id].item()) if gold_base_id >= 0 else float("-inf")
    cf_logp = float(log_probs[gold_cf_id].item()) if gold_cf_id >= 0 else float("-inf")
    return {
        "is_valid": True,
        "pred_token_id": pred_token_id,
        "base_logp": base_logp,
        "cf_logp": cf_logp,
    }


def _run_one_step_delta_intervention(
    model,
    tokenizer,
    layer_module,
    sample: dict[str, Any],
    delta_vec: np.ndarray,
    *,
    gold_base_id: int,
    gold_cf_id: int,
) -> dict[str, Any]:
    prompt = sample["prompt"]
    token_positions = compute_token_positions(prompt, tokenizer)
    answer_pos = token_positions.get("answer_start", -1)
    if answer_pos < 0:
        return {"is_valid": False, "invalid_reason": "missing_answer_start"}

    chat_prompt = format_chat_prompt(prompt, tokenizer)
    input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
    seq_len = input_ids.shape[1]
    delta_tensor = torch.tensor(delta_vec, dtype=torch.float32, device=model.device)

    def _hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden_new = hidden.clone()
        hidden_new[0, answer_pos:seq_len] = hidden_new[0, answer_pos:seq_len] + delta_tensor.to(hidden.dtype)
        if isinstance(output, tuple):
            return (hidden_new,) + output[1:]
        return hidden_new

    handle = layer_module.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            outputs = model(input_ids)
        log_probs = torch.nn.functional.log_softmax(outputs.logits[0, -1].detach().cpu().float(), dim=-1)
    finally:
        handle.remove()

    pred_token_id = int(torch.argmax(log_probs).item())
    base_logp = float(log_probs[gold_base_id].item()) if gold_base_id >= 0 else float("-inf")
    cf_logp = float(log_probs[gold_cf_id].item()) if gold_cf_id >= 0 else float("-inf")
    return {
        "is_valid": True,
        "pred_token_id": pred_token_id,
        "base_logp": base_logp,
        "cf_logp": cf_logp,
    }


def _summarize_first_token_records(
    records: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    valid_records = [record for record in records if record.get("is_valid", False)]
    if not valid_records:
        result = {
            "layer": layer_idx,
            "hook_point": hook_point,
            "n_total": len(records),
            "n_valid": 0,
            "flip_to_cf_count": 0,
            "flip_to_cf_rate": 0.0,
            "cf_preferred_count": 0,
            "cf_preferred_rate": 0.0,
            "mean_delta_logp": 0.0,
            "std_delta_logp": 0.0,
        }
        if extra_fields:
            result.update(extra_fields)
        return result

    flip_count = sum(1 for record in valid_records if record["flip_to_cf"])
    cf_preferred_count = sum(1 for record in valid_records if record["cf_preferred"])
    delta_logps = np.asarray([record["delta_logp"] for record in valid_records], dtype=np.float64)
    result = {
        "layer": layer_idx,
        "hook_point": hook_point,
        "n_total": len(records),
        "n_valid": len(valid_records),
        "flip_to_cf_count": int(flip_count),
        "flip_to_cf_rate": float(flip_count / len(valid_records)),
        "cf_preferred_count": int(cf_preferred_count),
        "cf_preferred_rate": float(cf_preferred_count / len(valid_records)),
        "mean_delta_logp": float(np.mean(delta_logps)),
        "std_delta_logp": float(np.std(delta_logps)),
    }
    if extra_fields:
        result.update(extra_fields)
    return result


def _baseline_attempt(
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    json_outputs = generate_text(
        model,
        tokenizer,
        [sample["prompt"] for sample in test_data],
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    yaml_outputs = generate_text(
        model,
        tokenizer,
        [sample["cf_prompt"] for sample in test_data],
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    json_eval = evaluate_batch(json_outputs, test_data, prompt_key="prompt")
    yaml_eval = evaluate_batch(yaml_outputs, test_data, prompt_key="cf_prompt")
    return {
        "json": json_eval,
        "yaml": yaml_eval,
        "json_outputs": json_outputs,
        "yaml_outputs": yaml_outputs,
    }


def run_step0_baseline(
    args: argparse.Namespace,
    output_dir: Path,
    model,
    tokenizer,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    step_dir = output_dir / "step0_baseline"
    step_dir.mkdir(parents=True, exist_ok=True)

    attempts = []
    active_field_modes = [args.field_mode]
    if args.allow_reduced_fallback and args.field_mode == "full":
        active_field_modes.append("reduced")

    final_train_data = None
    final_test_data = None
    final_split_meta = None
    final_attempt_summary = None

    for attempt_index, field_mode in enumerate(active_field_modes, start=1):
        train_data, test_data, split_meta = generate_structswitch_split(
            train_samples=args.train_samples,
            test_samples=args.test_samples,
            support_per_schema=args.support_per_schema,
            seed=args.seed,
            field_mode=field_mode,
        )
        baseline = _baseline_attempt(
            model,
            tokenizer,
            test_data,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens_baseline,
        )

        attempt_dir = step_dir / f"attempt_{attempt_index}_{field_mode}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(baseline["json"]["sample_rows"]).to_csv(attempt_dir / "json_baseline.csv", index=False)
        pd.DataFrame(baseline["yaml"]["sample_rows"]).to_csv(attempt_dir / "yaml_baseline.csv", index=False)

        attempt_summary = {
            "field_mode": field_mode,
            "split_meta": split_meta,
            "json": {key: value for key, value in baseline["json"].items() if key != "sample_rows"},
            "yaml": {key: value for key, value in baseline["yaml"].items() if key != "sample_rows"},
            "attempt_dir": str(attempt_dir),
        }
        attempts.append(attempt_summary)
        _save_json(attempt_dir / "summary.json", attempt_summary)

        min_exact = min(attempt_summary["json"]["exact_match"], attempt_summary["yaml"]["exact_match"])
        final_train_data = train_data
        final_test_data = test_data
        final_split_meta = split_meta
        final_attempt_summary = attempt_summary
        if min_exact >= args.baseline_target:
            break

    if final_attempt_summary is None or final_train_data is None or final_test_data is None or final_split_meta is None:
        raise RuntimeError("Baseline step produced no attempts")

    min_exact = min(final_attempt_summary["json"]["exact_match"], final_attempt_summary["yaml"]["exact_match"])
    gate_status = "pass" if min_exact >= args.baseline_target else "partial_pass"
    if min_exact < args.baseline_hard_floor:
        raise RuntimeError(
            f"Structured-format baseline stayed below hard floor ({min_exact:.3f} < {args.baseline_hard_floor:.3f}); "
            "task should be simplified further before running lifecycle experiments."
        )

    _write_jsonl(output_dir / "train_dataset.jsonl", final_train_data)
    _write_jsonl(output_dir / "test_dataset.jsonl", final_test_data)
    summary = {
        "attempts": attempts,
        "selected_field_mode": final_attempt_summary["field_mode"],
        "selected_split_meta": final_split_meta,
        "gate_status": gate_status,
    }
    _save_json(step_dir / "summary.json", summary)
    return final_train_data, final_test_data, summary


def run_step1_phase_a(
    args: argparse.Namespace,
    output_dir: Path,
    model,
    tokenizer,
    test_data: list[dict[str, Any]],
) -> dict[str, Any]:
    step_dir = output_dir / "step1_phase_a"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    phase_a_layers = _ordered_unique(sorted(args.phase_a_layers))
    cf_cache = _cache_answer_window_sequences(
        model,
        tokenizer,
        test_data,
        phase_a_layers,
        prompt_key="cf_prompt",
        desc="StructSwitch Phase A cache",
    )
    eval_context = _build_intervention_eval_context(tokenizer, test_data)
    baseline_first_token = _collect_first_token_baseline(model, tokenizer, test_data, prompt_key="prompt")
    layer_modules = _get_layers(model)

    per_layer = []
    sample_tables = []
    for layer_idx in tqdm(phase_a_layers, desc="StructSwitch Phase A layers"):
        records = []
        for sample_index, sample in enumerate(test_data):
            result = _run_one_step_window_patch(
                model,
                tokenizer,
                layer_modules[layer_idx],
                sample,
                cf_cache[sample_index][layer_idx],
                gold_base_id=eval_context["gold_base_ids"][sample_index],
                gold_cf_id=eval_context["gold_cf_ids"][sample_index],
            )
            baseline_pred_token_id = baseline_first_token[sample_index]["pred_token_id"]
            if result.get("is_valid", False):
                result.update(
                    {
                        "sample_id": sample["sample_id"],
                        "schema_name": sample["schema_name"],
                        "baseline_pred_token_id": baseline_pred_token_id,
                        "baseline_pred_token_text": _token_text(tokenizer, baseline_pred_token_id),
                        "pred_token_text": _token_text(tokenizer, result["pred_token_id"]),
                        "gold_base_token_text": eval_context["gold_base_tokens"][sample_index],
                        "gold_cf_token_text": eval_context["gold_cf_tokens"][sample_index],
                        "flip_to_cf": result["pred_token_id"] == eval_context["gold_cf_ids"][sample_index]
                        and baseline_pred_token_id != eval_context["gold_cf_ids"][sample_index],
                        "cf_preferred": result["cf_logp"] > result["base_logp"],
                        "delta_logp": result["cf_logp"] - result["base_logp"],
                    }
                )
            records.append(result)
        summary_row = _summarize_first_token_records(records, layer_idx=layer_idx, hook_point="resid_post")
        per_layer.append(summary_row)
        for record in records:
            if record.get("is_valid", False):
                sample_tables.append({"layer": layer_idx, **record})

    boundary = _compute_boundary(per_layer)
    df = pd.DataFrame(per_layer).sort_values("layer")
    df.to_csv(step_dir / "phase_a_curve.csv", index=False)
    pd.DataFrame(sample_tables).to_csv(step_dir / "phase_a_sample_records.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(df["layer"], df["flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965", label="whole residual")
    ax.axvline(boundary["boundary_layer"], color="#C44536", linestyle="--", linewidth=1.5, label=f"boundary=L{boundary['boundary_layer']}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("flip_to_cf_rate (first format token)")
    ax.set_title("Structured-format Phase A layer sweep")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(step_dir / "phase_a_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "phase_a_layers": phase_a_layers,
        "per_layer": {f"layer_{row['layer']}": row for row in per_layer},
        **boundary,
    }
    _save_json(result_path, summary)
    return summary


def run_step2_formation_curve(
    args: argparse.Namespace,
    output_dir: Path,
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    *,
    boundary_layer: int,
) -> dict[str, Any]:
    step_dir = output_dir / "step2_formation_curve"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    formation_layers = _ordered_unique(sorted(args.formation_layers))
    base_acts = _collect_layerwise_token_activations(
        model,
        tokenizer,
        train_data,
        formation_layers,
        prompt_key="prompt",
        batch_size=args.batch_size,
        desc="StructSwitch formation base",
    )
    cf_acts = _collect_layerwise_token_activations(
        model,
        tokenizer,
        train_data,
        formation_layers,
        prompt_key="cf_prompt",
        batch_size=args.batch_size,
        desc="StructSwitch formation cf",
    )

    target_pca = _compute_pca_basis(base_acts[boundary_layer], cf_acts[boundary_layer], rank=2)
    target_basis = target_pca["Vt"][:2]

    rows = []
    per_layer = {}
    for layer_idx in formation_layers:
        layer_pca = _compute_pca_basis(base_acts[layer_idx], cf_acts[layer_idx], rank=2)
        overlap = _subspace_overlap(layer_pca["Vt"][:2], target_basis, 2)
        row = {
            "layer": layer_idx,
            "mean_cosine_sq": overlap["mean_cosine_sq"],
            "first_canonical_cosine": overlap["canonical_cosines"][0],
            "second_canonical_cosine": overlap["canonical_cosines"][1],
            "rank2_explained_variance": layer_pca["explained_variance"][-1] if layer_pca["explained_variance"] else 0.0,
        }
        rows.append(row)
        per_layer[f"layer_{layer_idx}"] = {
            "layer": layer_idx,
            "overlap_to_target": overlap,
            "explained_variance": layer_pca["explained_variance"],
        }

    df = pd.DataFrame(rows).sort_values("layer")
    df.to_csv(step_dir / "formation_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(df["layer"], df["mean_cosine_sq"], marker="o", linewidth=2, color="#1B4965")
    ax.axvline(boundary_layer, color="#C44536", linestyle="--", linewidth=1.5, label=f"boundary=L{boundary_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("mean cos^2 to boundary rank-2 subspace")
    ax.set_title("Structured-format subspace formation")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(step_dir / "formation_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    pre_target = [row for row in rows if row["layer"] < boundary_layer]
    last_pre_alignment = float(pre_target[-1]["mean_cosine_sq"]) if pre_target else None
    max_pre_alignment = float(max(row["mean_cosine_sq"] for row in pre_target)) if pre_target else None
    target_jump = float(1.0 - last_pre_alignment) if last_pre_alignment is not None else None
    p1_pass = bool(pre_target and all(row["mean_cosine_sq"] < args.pre_boundary_threshold for row in pre_target))
    p2_pass = bool(target_jump is not None and target_jump > args.jump_threshold)

    summary = {
        "boundary_layer": boundary_layer,
        "layers": formation_layers,
        "last_pre_alignment": last_pre_alignment,
        "max_pre_alignment": max_pre_alignment,
        "target_jump": target_jump,
        "prediction_p1_pre_boundary_low_overlap": {
            "threshold": args.pre_boundary_threshold,
            "pass": p1_pass,
        },
        "prediction_p2_discrete_jump": {
            "threshold": args.jump_threshold,
            "pass": p2_pass,
        },
        "per_layer": per_layer,
        "target_basis": target_basis,
        "target_explained_variance": target_pca["explained_variance"],
    }
    _save_json(result_path, summary)
    return summary


def _load_synthetic_curve(args: argparse.Namespace) -> list[dict[str, Any]]:
    phase6_dir = _latest_child_dir(Path(args.synthetic_phase6_root))
    if phase6_dir is not None:
        phase6_summary = _load_json_if_exists(phase6_dir / "summary.json")
        phase6_rows = _deep_get(phase6_summary, ["step6a_post_write_lifecycle", "models", "gemma3_4b_it", "stitched_lifecycle_rows"])
        if phase6_rows:
            return phase6_rows

    phase3_dir = _latest_child_dir(Path(args.synthetic_phase3_root))
    if phase3_dir is not None:
        phase3_summary = _load_json_if_exists(phase3_dir / "summary.json")
        phase3_rows = []
        model_payload = _deep_get(phase3_summary, ["step17_subspace_formation", "models", "gemma3_4b_it"])
        if model_payload:
            for layer_idx in model_payload.get("layers", []):
                overlap = model_payload["per_layer"][f"layer_{layer_idx}"]["overlap_to_target"]["mean_cosine_sq"]
                phase3_rows.append({"layer": layer_idx, "mean_cosine_sq": overlap, "segment": "formation"})
        if phase3_rows:
            return phase3_rows

    return []


def run_step3_lifecycle(
    args: argparse.Namespace,
    output_dir: Path,
    formation_summary: dict[str, Any],
) -> dict[str, Any]:
    step_dir = output_dir / "step3_lifecycle"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    boundary_layer = int(formation_summary["boundary_layer"])
    formation_rows = [
        {
            "layer": payload["layer"],
            "mean_cosine_sq": payload["overlap_to_target"]["mean_cosine_sq"],
            "segment": "formation" if payload["layer"] < boundary_layer else "post_write",
        }
        for payload in formation_summary["per_layer"].values()
    ]
    formation_rows = sorted(formation_rows, key=lambda row: row["layer"])
    target_decay_layer = boundary_layer + 7
    post_boundary_rows = [row for row in formation_rows if row["layer"] >= boundary_layer]
    if not post_boundary_rows:
        raise ValueError("Lifecycle curve is missing all post-boundary rows")
    candidate_rows = [row for row in post_boundary_rows if row["layer"] >= target_decay_layer]
    boundary_plus_7_row = candidate_rows[0] if candidate_rows else post_boundary_rows[-1]
    boundary_plus_7 = boundary_plus_7_row["layer"]
    p3_pass = boundary_plus_7_row["mean_cosine_sq"] < args.decay_threshold

    pd.DataFrame(formation_rows).to_csv(step_dir / "stitched_lifecycle_curve.csv", index=False)

    synthetic_rows = _load_synthetic_curve(args)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    natural_df = pd.DataFrame(formation_rows)
    axes[0].plot(natural_df["layer"], natural_df["mean_cosine_sq"], marker="o", linewidth=2, color="#1B4965")
    axes[0].axvline(boundary_layer, color="#C44536", linestyle="--", linewidth=1.5)
    axes[0].set_title("Naturalistic lifecycle")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("mean cos^2")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(natural_df["layer"], natural_df["mean_cosine_sq"], marker="o", linewidth=2, color="#1B4965", label="naturalistic")
    if synthetic_rows:
        synthetic_df = pd.DataFrame(synthetic_rows).sort_values("layer")
        axes[1].plot(synthetic_df["layer"], synthetic_df["mean_cosine_sq"], marker="o", linewidth=2, color="#C44536", label="synthetic")
    axes[1].axvline(boundary_layer, color="#5A5A66", linestyle="--", linewidth=1.2)
    axes[1].set_title("Naturalistic vs synthetic lifecycle")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("mean cos^2")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(step_dir / "lifecycle_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "boundary_layer": boundary_layer,
        "boundary_plus_7_layer": boundary_plus_7,
        "boundary_plus_7_overlap": boundary_plus_7_row["mean_cosine_sq"],
        "prediction_p3_post_write_decay": {
            "threshold": args.decay_threshold,
            "pass": p3_pass,
        },
        "stitched_lifecycle_rows": formation_rows,
        "synthetic_rows_available": bool(synthetic_rows),
        "synthetic_rows": synthetic_rows,
    }
    _save_json(result_path, summary)
    return summary


def run_step4_forward_transplant(
    args: argparse.Namespace,
    output_dir: Path,
    model,
    tokenizer,
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    *,
    boundary_layer: int,
) -> dict[str, Any]:
    step_dir = output_dir / "step4_forward_transplant"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    num_layers = len(_get_layers(model))
    step_dir.mkdir(parents=True, exist_ok=True)
    target_layers = _ordered_unique(
        [layer_idx for layer_idx in range(boundary_layer - args.forward_span, boundary_layer + args.forward_span + 1) if 0 <= layer_idx < num_layers]
    )

    train_base = _collect_layerwise_token_activations(
        model,
        tokenizer,
        train_data,
        [boundary_layer],
        prompt_key="prompt",
        batch_size=args.batch_size,
        desc="Forward transplant train base",
    )[boundary_layer]
    train_cf = _collect_layerwise_token_activations(
        model,
        tokenizer,
        train_data,
        [boundary_layer],
        prompt_key="cf_prompt",
        batch_size=args.batch_size,
        desc="Forward transplant train cf",
    )[boundary_layer]
    target_basis = _compute_pca_basis(train_base, train_cf, rank=2)["Vt"][:2]

    test_base = _collect_layerwise_token_activations(
        model,
        tokenizer,
        test_data,
        [boundary_layer],
        prompt_key="prompt",
        batch_size=args.batch_size,
        desc="Forward transplant test base",
    )[boundary_layer]
    test_cf = _collect_layerwise_token_activations(
        model,
        tokenizer,
        test_data,
        [boundary_layer],
        prompt_key="cf_prompt",
        batch_size=args.batch_size,
        desc="Forward transplant test cf",
    )[boundary_layer]
    rank2_deltas = _project_rank_delta(test_cf - test_base, target_basis)

    eval_context = _build_intervention_eval_context(tokenizer, test_data)
    baseline_first_token = _collect_first_token_baseline(model, tokenizer, test_data, prompt_key="prompt")
    layer_modules = _get_layers(model)

    rows = []
    sample_records = []
    for layer_idx in tqdm(target_layers, desc="Forward transplant layers"):
        records = []
        for sample_index, sample in enumerate(test_data):
            result = _run_one_step_delta_intervention(
                model,
                tokenizer,
                layer_modules[layer_idx],
                sample,
                rank2_deltas[sample_index],
                gold_base_id=eval_context["gold_base_ids"][sample_index],
                gold_cf_id=eval_context["gold_cf_ids"][sample_index],
            )
            baseline_pred_token_id = baseline_first_token[sample_index]["pred_token_id"]
            if result.get("is_valid", False):
                result.update(
                    {
                        "sample_id": sample["sample_id"],
                        "schema_name": sample["schema_name"],
                        "baseline_pred_token_id": baseline_pred_token_id,
                        "pred_token_text": _token_text(tokenizer, result["pred_token_id"]),
                        "flip_to_cf": result["pred_token_id"] == eval_context["gold_cf_ids"][sample_index]
                        and baseline_pred_token_id != eval_context["gold_cf_ids"][sample_index],
                        "cf_preferred": result["cf_logp"] > result["base_logp"],
                        "delta_logp": result["cf_logp"] - result["base_logp"],
                    }
                )
            records.append(result)
        row = _summarize_first_token_records(
            records,
            layer_idx=layer_idx,
            hook_point="resid_post",
            extra_fields={"source_boundary_layer": boundary_layer},
        )
        rows.append(row)
        for record in records:
            if record.get("is_valid", False):
                sample_records.append({"target_layer": layer_idx, **record})

    pd.DataFrame(rows).sort_values("layer").to_csv(step_dir / "forward_transplant_curve.csv", index=False)
    pd.DataFrame(sample_records).to_csv(step_dir / "forward_transplant_sample_records.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    df = pd.DataFrame(rows).sort_values("layer")
    ax.plot(df["layer"], df["flip_to_cf_rate"], marker="o", linewidth=2, color="#1B4965")
    ax.axvline(boundary_layer, color="#C44536", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Target layer")
    ax.set_ylabel("flip_to_cf_rate (first format token)")
    ax.set_title("Boundary rank-2 forward transplant")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(step_dir / "forward_transplant_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "boundary_layer": boundary_layer,
        "target_layers": target_layers,
        "rows": rows,
    }
    _save_json(result_path, summary)
    return summary


def run_step5_summary(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    step0_summary: dict[str, Any],
    step1_summary: dict[str, Any],
    step2_summary: dict[str, Any],
    step3_summary: dict[str, Any],
    step4_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    step_dir = output_dir / "step5_summary"
    result_path = step_dir / "summary.json"
    if result_path.exists():
        return _load_json(result_path)

    step_dir.mkdir(parents=True, exist_ok=True)
    phase_a_rows = sorted(step1_summary["per_layer"].values(), key=lambda row: row["layer"])
    phase_a_with_ci = []
    for row in phase_a_rows:
        interval = _wilson_interval(row["flip_to_cf_count"], row["n_valid"])
        phase_a_with_ci.append({**row, "wilson95": interval})
    pd.DataFrame(
        [
            {
                **{key: value for key, value in row.items() if key != "wilson95"},
                "flip_wilson_low": row["wilson95"]["low"],
                "flip_wilson_high": row["wilson95"]["high"],
            }
            for row in phase_a_with_ci
        ]
    ).to_csv(step_dir / "phase_a_with_wilson.csv", index=False)

    prediction_table = [
        {
            "prediction": "P1_pre_boundary_overlap_low",
            "threshold": args.pre_boundary_threshold,
            "observed": step2_summary["max_pre_alignment"],
            "pass": step2_summary["prediction_p1_pre_boundary_low_overlap"]["pass"],
        },
        {
            "prediction": "P2_discrete_boundary_jump",
            "threshold": args.jump_threshold,
            "observed": step2_summary["target_jump"],
            "pass": step2_summary["prediction_p2_discrete_jump"]["pass"],
        },
        {
            "prediction": "P3_post_write_decay_boundary_plus_7",
            "threshold": args.decay_threshold,
            "observed": step3_summary["boundary_plus_7_overlap"],
            "pass": step3_summary["prediction_p3_post_write_decay"]["pass"],
        },
    ]
    pd.DataFrame(prediction_table).to_csv(step_dir / "prediction_table.csv", index=False)
    support_count = sum(1 for row in prediction_table if row["pass"])
    if support_count == 3:
        support_label = "strong_support"
    elif support_count == 2:
        support_label = "partial_support"
    else:
        support_label = "hypothesis_not_supported"

    summary = {
        "selected_field_mode": step0_summary["selected_field_mode"],
        "baseline_gate_status": step0_summary["gate_status"],
        "boundary_layer": step1_summary["boundary_layer"],
        "largest_jump": step1_summary["largest_jump"],
        "prediction_table": prediction_table,
        "support_count": support_count,
        "support_label": support_label,
        "phase_a_rows_with_wilson": phase_a_with_ci,
        "step4_available": step4_summary is not None,
        "step4_summary": step4_summary,
    }
    _save_json(result_path, summary)
    return summary


def main() -> None:
    args = parse_args()
    output_dir = _prepare_output_dir(args)
    _save_json(output_dir / "config_resolved.json", vars(args))

    model, tokenizer, model_config = load_model_from_config(args.model_config)
    summary: dict[str, Any] = {
        "config": vars(args),
        "model_config": model_config,
    }
    train_data = None
    test_data = None
    step0_summary = None
    step1_summary = None
    step2_summary = None
    step3_summary = None
    step4_summary = None

    try:
        if any(step in args.steps for step in ["0", "1", "2", "3", "4", "5"]):
            train_data, test_data, step0_summary = run_step0_baseline(args, output_dir, model, tokenizer)
            summary["step0_baseline"] = step0_summary

        if "1" in args.steps:
            if test_data is None:
                raise RuntimeError("Step 1 requires test_data from Step 0")
            step1_summary = run_step1_phase_a(args, output_dir, model, tokenizer, test_data)
            summary["step1_phase_a"] = step1_summary

        if "2" in args.steps:
            if train_data is None or step1_summary is None:
                raise RuntimeError("Step 2 requires train_data and Step 1 summary")
            step2_summary = run_step2_formation_curve(
                args,
                output_dir,
                model,
                tokenizer,
                train_data,
                boundary_layer=step1_summary["boundary_layer"],
            )
            summary["step2_formation_curve"] = step2_summary

        if "3" in args.steps:
            if step2_summary is None:
                raise RuntimeError("Step 3 requires Step 2 summary")
            step3_summary = run_step3_lifecycle(args, output_dir, step2_summary)
            summary["step3_lifecycle"] = step3_summary

        if "4" in args.steps:
            if train_data is None or test_data is None or step1_summary is None:
                raise RuntimeError("Step 4 requires datasets and Step 1 summary")
            step4_summary = run_step4_forward_transplant(
                args,
                output_dir,
                model,
                tokenizer,
                train_data,
                test_data,
                boundary_layer=step1_summary["boundary_layer"],
            )
            summary["step4_forward_transplant"] = step4_summary

        if "5" in args.steps:
            if step0_summary is None or step1_summary is None or step2_summary is None or step3_summary is None:
                raise RuntimeError("Step 5 requires Steps 0-3")
            summary["step5_summary"] = run_step5_summary(
                args,
                output_dir,
                step0_summary=step0_summary,
                step1_summary=step1_summary,
                step2_summary=step2_summary,
                step3_summary=step3_summary,
                step4_summary=step4_summary,
            )
    finally:
        _release_model(model, tokenizer)

    _save_json(output_dir / "summary.json", summary)
    print(json.dumps({"output_dir": str(output_dir), "steps": args.steps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
