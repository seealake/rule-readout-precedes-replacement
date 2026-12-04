"""Offline early-state interventions and paired writer-path blocking/transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.run_matched_layer_scan import (
    batches,
    check_resources,
    decode_batch,
    digest,
    patch_hook,
    prepare_tokens,
    save_json,
)
from src.models.hf_wrapper import _get_layers, _is_complete_model_dir, load_model
from src.runtime import resolve_model_source


def head_patch_pre_hook(tokens, pairs, source_heads, source_rows, *, head_slot, head_index,
                        head_dim, seq_len, scope="answer_window", calls=None):
    if scope not in ("answer_window", "marker"):
        raise ValueError(f"Unknown receiver scope: {scope}")
    if len(pairs) != len(source_rows):
        raise ValueError("Each receiver needs one source row")

    def hook(_module, inputs):
        hidden = inputs[0]
        if calls is not None:
            calls.append(int(hidden.shape[1]))
        if hidden.shape[1] != seq_len:
            return None
        start, end = head_index * head_dim, (head_index + 1) * head_dim
        if end > hidden.shape[-1] or start < 0:
            raise ValueError("Head slice is outside o_proj input")
        changed = hidden.clone()
        for row, ((base, _), source_row) in enumerate(zip(pairs, source_rows)):
            marker = tokens[base]["marker"]
            length = seq_len - marker if scope == "answer_window" else 1
            value = np.array(source_heads[source_row, :length, head_slot])
            if value.shape != (length, head_dim):
                raise ValueError("Head donor shape does not match the receiver window")
            changed[row, marker:marker + length, start:end] = torch.as_tensor(
                value, device=hidden.device, dtype=hidden.dtype)
        return (changed,) + inputs[1:]

    return hook


def delta_metrics(edited, base, cf):
    delta = np.asarray(edited, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    target = np.asarray(cf, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    delta_norm, target_norm = float(np.linalg.norm(delta)), float(np.linalg.norm(target))
    dot = float(np.dot(delta.ravel(), target.ravel()))
    return {
        "delta_norm": delta_norm,
        "cf_delta_norm": target_norm,
        "cosine_to_cf_delta": dot / (delta_norm * target_norm) if delta_norm and target_norm else None,
        "cf_projection": dot / target_norm**2 if target_norm else None,
    }


def group_bootstrap(values, groups, *, n_boot, seed):
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(groups) or not np.isfinite(values).all() or n_boot <= 0:
        raise ValueError("Bootstrap requires finite paired values, groups and a positive draw count")
    if not len(values):
        return None
    keys = sorted(set(tuple(group) for group in groups))
    index = {group: i for i, group in enumerate(keys)}
    group_ids = np.array([index[tuple(group)] for group in groups])
    sums = np.bincount(group_ids, weights=values, minlength=len(keys))
    counts = np.bincount(group_ids, minlength=len(keys))
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high),
            "n_observations": len(values), "n_groups": len(keys), "n_boot": n_boot,
            "unit": "rule1_prequery_postquery_group", "seed": seed}


def _metrics(rows, config):
    if not rows:
        return {"n": 0}
    groups = [row["group_key"] for row in rows]
    result = {
        "n": len(rows),
        "flip_count": sum(row["flip_to_cf"] for row in rows),
        "base_correct": sum(row["parsed_base"] == row["gold_base"] for row in rows),
        "cf_correct": sum(row["parsed_cf"] == row["gold_cf"] for row in rows),
        "patched_cf_hits": sum(row["parsed"] == row["gold_cf"] for row in rows),
    }
    for metric in ("flip_to_cf", "margin", "margin_change"):
        result[metric] = group_bootstrap([row[metric] for row in rows], groups,
            n_boot=config["bootstrap_samples"], seed=config["bootstrap_seed"])
    return result


def summarize_condition(records, splits, config):
    by_seed = {}
    pooled = []
    for seed, split in splits.items():
        rows = [records[f"{p['base_index']}:{p['cf_index']}"] for p in split["test_pairs"]]
        pooled.extend(rows)
        by_seed[seed] = {"all": _metrics(rows, config), "different_target": _metrics(
            [row for row in rows if row["gold_base"] != row["gold_cf"]], config)}
    return {"per_seed": by_seed, "pooled": {"all": _metrics(pooled, config),
        "different_target": _metrics([row for row in pooled if row["gold_base"] != row["gold_cf"]], config)}}


def summarize_contrasts(conditions, splits, config):
    definitions = {
        "total_early_effect": ("early", None),
        "blocked_by_h3": ("early", "block_h3"),
        "transferred_by_h3": ("transfer_h3", None),
        "blocked_by_h0": ("early", "block_h0"),
        "transferred_by_h0": ("transfer_h0", None),
        "h3_vs_h0_blocking": ("block_h0", "block_h3"),
        "h3_vs_h0_transfer": ("transfer_h3", "transfer_h0"),
    }
    result = {}
    for name, (left, right) in definitions.items():
        comparisons = {}
        for key, row in conditions[left].items():
            reference = conditions[right][key] if right else None
            comparisons[key] = {
                **row,
                "margin": row["margin"] - (reference["margin"] if reference else row["base_margin"]),
                "flip_difference": int(row["flip_to_cf"]) - (int(reference["flip_to_cf"]) if reference else 0),
            }
        by_seed, pooled = {}, []
        for seed, split in splits.items():
            rows = [comparisons[f"{p['base_index']}:{p['cf_index']}"] for p in split["test_pairs"]]
            pooled.extend(rows)
            by_seed[seed] = _contrast_metrics(rows, config)
        result[name] = {"per_seed": by_seed, "pooled": _contrast_metrics(pooled, config)}
    return result


def _contrast_metrics(rows, config):
    result = {}
    for subset_name, selected in (("all", rows), ("different_target", [
            row for row in rows if row["gold_base"] != row["gold_cf"]])):
        groups = [row["group_key"] for row in selected]
        result[subset_name] = {metric: group_bootstrap([row[metric] for row in selected], groups,
            n_boot=config["bootstrap_samples"], seed=config["bootstrap_seed"])
            for metric in ("margin", "flip_difference")}
    return result


def _open_array(path, shape, *, existing_required=False):
    if existing_required and not path.exists():
        raise FileNotFoundError(f"Progress references a missing array: {path}")
    array = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+",
                                    dtype=np.float32, shape=shape)
    if tuple(array.shape) != tuple(shape) or array.dtype != np.float32:
        raise ValueError(f"Array schema differs from expected: {path}")
    return array


def _payload(path, identity):
    data = json.loads(path.read_text()) if path.exists() else {"identity": identity, "records": {}}
    if data["identity"] != identity:
        raise ValueError(f"Existing results use a different protocol: {path}")
    return data


def _head_capture(projector, head_dim, heads, tokens, base_indices, target_rows, array, seq_len, calls):
    def capture(_module, inputs):
        hidden = inputs[0]
        calls.append(int(hidden.shape[1]))
        if hidden.shape[1] != seq_len:
            return
        for row, (base, target) in enumerate(zip(base_indices, target_rows)):
            window = hidden[row, tokens[base]["marker"]:]
            for slot, head in enumerate(heads):
                value = window[:, head * head_dim:(head + 1) * head_dim]
                array[target, :len(window), slot] = value.detach().float().cpu().numpy()
    return projector.register_forward_pre_hook(capture)


def _record(decoded, base, cf, inventory, baselines, early_calls, head_calls):
    gold_base, gold_cf = inventory[base]["gold_answer"], inventory[cf]["gold_answer"]
    b, c = ("X", "Y", "Z").index(gold_base), ("X", "Y", "Z").index(gold_cf)
    base_output, cf_output = baselines[str(base)], baselines[str(cf)]
    margin = decoded["first_symbol_log_probs"][c] - decoded["first_symbol_log_probs"][b]
    base_margin = base_output["first_symbol_log_probs"][c] - base_output["first_symbol_log_probs"][b]
    cf_margin = cf_output["first_symbol_log_probs"][c] - cf_output["first_symbol_log_probs"][b]
    return {**decoded, "base_index": base, "cf_index": cf, "group_key": inventory[base]["group_key"],
        "gold_base": gold_base, "gold_cf": gold_cf,
        "parsed_base": base_output["parsed"], "parsed_cf": cf_output["parsed"],
        "flip_to_cf": decoded["parsed"] == gold_cf and decoded["parsed"] != base_output["parsed"],
        "margin": margin, "base_margin": base_margin, "cf_margin": cf_margin,
        "margin_change": margin - base_margin,
        "early_hook_lengths": list(early_calls), "head_hook_lengths": list(head_calls)}


def collect_natural_heads(model, tokenizer, config, base_config, tokens, symbol_ids,
                          projector, head_dim, heads, cache, output, identity, reference):
    path = output / "natural.json"
    payload = _payload(path, identity)
    records = payload["records"]
    width = max(len(row["window_ids"]) for row in tokens)
    array = _open_array(cache / "natural_heads.npy", (len(tokens), width, len(heads), head_dim),
                        existing_required=bool(records))
    todo = [i for i in range(len(tokens)) if str(i) not in records]
    for indices in batches(todo, tokens, config["batch_size"]):
        check_resources(base_config, cache)
        ids = torch.tensor([tokens[i]["input_ids"] for i in indices], device=model.device)
        calls = []
        handle = _head_capture(projector, head_dim, heads, tokens, indices, indices, array, ids.shape[1], calls)
        try:
            decoded = decode_batch(model, tokenizer, ids, symbol_ids, base_config["max_new_tokens"])
        finally:
            handle.remove()
        for index, row in zip(indices, decoded):
            old = reference[str(index)]
            if row["token_ids"] != old["token_ids"]:
                raise AssertionError(f"Natural generation differs from the matching cache at prompt {index}")
            np.testing.assert_allclose(row["first_symbol_log_probs"], old["first_symbol_log_probs"],
                atol=config["baseline_logprob_atol"], rtol=0)
            records[str(index)] = {**row, "hook_lengths": list(calls), "gold": old["gold"]}
        array.flush()
        save_json(path, payload)
        print("BRIDGE NATURAL", len(records), "/", len(tokens), flush=True)
    payload["complete"] = len(records) == len(tokens)
    save_json(path, payload)
    return array, records


def validate_head_hooks(model, tokenizer, config, base_config, tokens, symbol_ids,
                        projector, head_dim, heads, output):
    reports = []
    for indices in batches(config["validation_indices"], tokens, config["batch_size"]):
        ids = torch.tensor([tokens[i]["input_ids"] for i in indices], device=model.device)
        seq_len = ids.shape[1]
        captured = {}
        def capture(_module, inputs, result):
            if inputs[0].shape[1] == seq_len:
                captured["input"] = inputs[0][:, -1].detach().float().cpu()
                captured["output"] = result[:, -1].detach().float().cpu()
                width = max(len(tokens[index]["window_ids"]) for index in indices)
                local_heads = np.zeros((len(indices), width, len(heads), head_dim), dtype=np.float32)
                for row, index in enumerate(indices):
                    window = inputs[0][row, tokens[index]["marker"]:]
                    for slot, head in enumerate(heads):
                        value = window[:, head * head_dim:(head + 1) * head_dim]
                        local_heads[row, :len(window), slot] = value.detach().float().cpu().numpy()
                captured["heads"] = local_heads
        handle = projector.register_forward_hook(capture)
        try:
            baseline = decode_batch(model, tokenizer, ids, symbol_ids, base_config["max_new_tokens"])
        finally:
            handle.remove()
        weight = projector.weight.detach().float().cpu()
        reconstructed = sum(F.linear(captured["input"][:, start:start + head_dim], weight[:, start:start + head_dim])
            for start in range(0, weight.shape[1], head_dim))
        if projector.bias is not None:
            reconstructed += projector.bias.detach().float().cpu()
        denom = float(captured["output"].norm())
        relative_error = float((reconstructed - captured["output"]).norm()) / denom if denom else 0.0
        if relative_error > config["projection_relative_tolerance"]:
            raise AssertionError(f"Head decomposition relative error {relative_error} is too large")
        for slot, head in enumerate(heads):
            calls = []
            hook = head_patch_pre_hook(tokens, [(i, i) for i in indices], captured["heads"], list(range(len(indices))),
                head_slot=slot, head_index=head, head_dim=head_dim, seq_len=seq_len, calls=calls)
            handle = projector.register_forward_pre_hook(hook)
            try:
                identity = decode_batch(model, tokenizer, ids, symbol_ids, base_config["max_new_tokens"])
            finally:
                handle.remove()
            for index, before, after in zip(indices, baseline, identity):
                if before["token_ids"] != after["token_ids"]:
                    raise AssertionError(f"Self-head replacement changed prompt {index} tokens")
                np.testing.assert_allclose(before["first_symbol_log_probs"], after["first_symbol_log_probs"],
                    atol=config["identity_logprob_atol"], rtol=0)
                reports.append({"prompt_index": index, "head": head, "baseline": before,
                    "self_head": after, "hook_lengths": calls, "projection_relative_error": relative_error})
    save_json(output / "validation.json", {"passed": True, "records": reports})
    print("BRIDGE VALIDATION PASSED", flush=True)


def evaluate_condition(model, tokenizer, config, base_config, inventory, splits, tokens, symbol_ids,
                       windows, activations, natural_heads, baselines, blocks, projector, head_dim,
                       heads, union, cache, output, identity, *, name, early_layer=None,
                       source_position=None, writer_head=None, donor_heads=None, donor_rows=None,
                       receiver_scope="answer_window", capture_induced=False, reference_path=None):
    path = output / "conditions" / f"{name}.json"
    payload = _payload(path, identity)
    records = payload["records"]
    if payload.get("complete"):
        return payload
    pair_rows = {pair: i for i, pair in enumerate(union)}
    pending = [pair for pair in union if f"{pair[0]}:{pair[1]}" not in records]
    width = max(len(row["window_ids"]) for row in tokens)
    induced_heads = traces = None
    if capture_induced:
        induced_heads = _open_array(cache / f"{name}_heads.npy",
            (len(union), width, len(heads), head_dim), existing_required=bool(records))
        traces = _open_array(cache / f"{name}_traces.npy",
            (len(union), len(config["trajectory_layers"]), 2, activations.shape[-1]), existing_required=bool(records))
        head_weights = {head: projector.weight[:, head * head_dim:(head + 1) * head_dim].detach().float().cpu().numpy()
                        for head in heads}
    reference = None
    if reference_path is not None and reference_path.exists():
        reference = json.loads(reference_path.read_text())
    start_time = time.monotonic()
    for pairs in batches(pending, tokens, config["batch_size"]):
        check_resources(base_config, cache)
        ids = torch.tensor([tokens[b]["input_ids"] for b, _ in pairs], device=model.device)
        seq_len = ids.shape[1]
        handles, early_calls, head_calls = [], [], []
        # Register the intervention before residual captures at the same layer.
        if early_layer is not None:
            handles.append(blocks[early_layer].register_forward_hook(patch_hook(
                tokens, pairs, windows, early_layer, source_position, seq_len, early_calls)))
        if writer_head is not None:
            source_rows = [donor_rows[pair_rows[pair]] for pair in pairs]
            handles.append(projector.register_forward_pre_hook(head_patch_pre_hook(
                tokens, pairs, donor_heads, source_rows, head_slot=heads.index(writer_head),
                head_index=writer_head, head_dim=head_dim, seq_len=seq_len,
                scope=receiver_scope, calls=head_calls)))
        if capture_induced:
            handles.append(_head_capture(projector, head_dim, heads, tokens,
                [pair[0] for pair in pairs], [pair_rows[pair] for pair in pairs],
                induced_heads, seq_len, head_calls))
            for trace_index, layer in enumerate(config["trajectory_layers"]):
                def capture(_module, _inputs, result, ti=trace_index):
                    hidden = result[0] if isinstance(result, tuple) else result
                    if hidden.shape[1] != seq_len:
                        return
                    for row, pair in enumerate(pairs):
                        base = pair[0]
                        value = hidden[row, [tokens[base]["marker"], tokens[base]["final_prompt"]]]
                        traces[pair_rows[pair], ti] = value.detach().float().cpu().numpy()
                handles.append(blocks[layer].register_forward_hook(capture))
        try:
            decoded = decode_batch(model, tokenizer, ids, symbol_ids, base_config["max_new_tokens"])
        finally:
            for handle in handles:
                handle.remove()
        for pair, row in zip(pairs, decoded):
            base, cf = pair
            key = f"{base}:{cf}"
            record = _record(row, base, cf, inventory, baselines, early_calls, head_calls)
            if reference is not None:
                old = reference["records"][key]
                if row["token_ids"] != old["token_ids"]:
                    raise AssertionError(f"Early intervention differs from existing matched patch: {name}, {key}")
                np.testing.assert_allclose(row["first_symbol_log_probs"], old["first_symbol_log_probs"],
                    atol=config["baseline_logprob_atol"], rtol=0)
            if capture_induced:
                record["trajectory"] = {}
                for ti, layer in enumerate(config["trajectory_layers"]):
                    record["trajectory"][str(layer)] = {position: delta_metrics(
                        traces[pair_rows[pair], ti, pi], activations[base, layer, pi], activations[cf, layer, pi])
                        for pi, position in enumerate(("marker", "final_prompt"))}
                length = len(tokens[base]["window_ids"])
                record["head_changes"] = {str(head): delta_metrics(
                    induced_heads[pair_rows[pair], :length, slot], natural_heads[base, :length, slot],
                    natural_heads[cf, :length, slot]) for slot, head in enumerate(heads)}
                record["projected_head_changes"] = {}
                for slot, head in enumerate(heads):
                    delta = (induced_heads[pair_rows[pair], :length, slot] - natural_heads[base, :length, slot])
                    target = natural_heads[cf, :length, slot] - natural_heads[base, :length, slot]
                    projected, projected_target = delta @ head_weights[head].T, target @ head_weights[head].T
                    record["projected_head_changes"][str(head)] = delta_metrics(
                        projected, np.zeros_like(projected), projected_target)
            records[key] = record
        if capture_induced:
            induced_heads.flush()
            traces.flush()
        save_json(path, payload)
    payload.update(complete=True, early_layer=early_layer, source_position=source_position,
        writer_head=writer_head, receiver_scope=receiver_scope, capture_induced=capture_induced,
        existing_patch_verified=str(reference_path) if reference is not None else None,
        summary=summarize_condition(records, splits, config))
    save_json(path, payload)
    print("BRIDGE CONDITION", name, "flips", payload["summary"]["pooled"]["all"]["flip_count"],
          "seconds", round(time.monotonic() - start_time, 1), flush=True)
    return payload


def summarize_results(output, splits, config, identity):
    summary = {"identity": identity, "conditions": {}, "bridges": {}, "complete": True,
        "bootstrap_unit": "rule1_prequery_postquery_group_across_seeds",
        "margin": "log_p_cf_gold_minus_log_p_base_gold", "same_target_margin": 0,
        "induced_head_source": "actual_early_intervention_forward",
        "writer_controls_source": "natural_counterfactual_forward"}
    expected = [f"natural_cf_h{config['target_head']}_answer_window", f"natural_cf_h{config['target_head']}_marker",
                f"natural_cf_h{config['control_head']}_answer_window"]
    examples = {}
    for layer in config["early_layers"]:
        for position in config["source_positions"]:
            key = f"L{layer}_{position}"
            names = ["early", "block_h3", "transfer_h3", "block_h0", "transfer_h0"]
            conditions = {}
            for name in names:
                condition = f"{key}_{name}"
                expected.append(condition)
                path = output / "conditions" / f"{condition}.json"
                if path.exists():
                    payload = _payload(path, identity)
                    if payload.get("complete"):
                        conditions[name] = payload["records"]
            if len(conditions) == len(names):
                summary["bridges"][key] = summarize_contrasts(conditions, splits, config)
    fixed_pairs = splits[str(config["seeds"][0])]["test_pairs"][:3]
    for name in expected:
        path = output / "conditions" / f"{name}.json"
        if not path.exists():
            summary["complete"] = False
            continue
        payload = _payload(path, identity)
        if not payload.get("complete"):
            summary["complete"] = False
            continue
        summary["conditions"][name] = payload["summary"]
        examples[name] = [payload["records"][f"{p['base_index']}:{p['cf_index']}"] for p in fixed_pairs]
    save_json(output / "summary.json", summary)
    save_json(output / "trace_examples.json", {"selection": "first_three_test_pairs_of_first_configured_seed",
              "pairs": fixed_pairs, "conditions": examples})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment/early_pathway_mediation.yaml")
    parser.add_argument("--phase", choices=("collect-heads", "run", "all", "summarize"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    base_config = yaml.safe_load(Path(config["base_config"]).read_text())
    spec = base_config["models"][config["model"]]
    source_cache = Path(base_config["cache_root"]).resolve() / config["model"]
    source_output = Path(base_config["output_root"]).resolve() / config["model"]
    cache, output = Path(config["cache_dir"]).resolve(), Path(config["output_dir"]).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source_cache / "metadata.json").read_text())
    if not metadata["complete"] or metadata["dtype"] != "bfloat16" or metadata["quantized"]:
        raise ValueError("Bridge requires the complete unquantized bf16 activation cache")
    if metadata["repo"] != spec["repo"] or metadata["revision"] != spec["revision"]:
        raise ValueError("Configured model differs from the activation cache")
    inventory = json.loads((source_cache / "prompts.json").read_text())
    splits = json.loads((source_cache / "splits.json").read_text())
    config["seeds"] = list(base_config["seeds"])
    if set(splits) != {str(seed) for seed in config["seeds"]}:
        raise ValueError("Split seeds differ from the experiment config")
    heads = [config["target_head"], config["control_head"]]
    if heads != [3, 0]:
        raise ValueError("This prespecified bridge uses target head 3 and control head 0")
    if any(layer >= config["writer_layer"] for layer in config["early_layers"]):
        raise ValueError("Early intervention layers must precede the writer")
    sources = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
        __file__, "scripts/run_matched_layer_scan.py", "src/models/hf_wrapper.py")}
    execution = {"max_new_tokens": base_config["max_new_tokens"], "dtype": "bfloat16", "attention": "sdpa"}
    identity = digest({"cache_identity": metadata["identity"], "config": config, "execution": execution,
                       "sources": sources, "protocol": "prefill_pre_o_proj_induced_head_bridge_v1"})
    if (output / "resolved_config.json").exists():
        if json.loads((output / "resolved_config.json").read_text())["identity"] != identity:
            raise ValueError("Existing bridge output was generated by different code or configuration")
    save_json(output / "resolved_config.json", {"identity": identity, "config": config,
        "execution": execution, "source_cache": str(source_cache), "cache_identity": metadata["identity"],
        "source_sha256": sources})
    if args.phase == "summarize":
        summarize_results(output, splits, config, identity)
        return
    torch.set_num_threads(base_config["torch_threads"])
    torch.set_num_interop_threads(1)
    check_resources(base_config, cache)
    free, total = torch.cuda.mem_get_info()
    if free < spec["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient free GPU memory; no competing process will be stopped")
    from src.runtime import apply_gpu_memory_limit

    apply_gpu_memory_limit(base_config.get("gpu_memory_limit_gib"), total)
    torch.cuda.reset_peak_memory_stats()
    snapshot = resolve_model_source(spec, base_config, is_complete_fn=_is_complete_model_dir)
    print("BRIDGE LOAD", snapshot, flush=True)
    model, tokenizer = load_model(str(snapshot), dtype="bfloat16", device_map="cuda:0",
                                  load_in_8bit=False, attn_implementation="sdpa",
                                  revision=spec.get("revision"))
    blocks = _get_layers(model)
    tokens = prepare_tokens(inventory, tokenizer)
    if tokens != json.loads((source_cache / "tokenization.json").read_text()):
        raise ValueError("Tokenization differs from the matching activation cache")
    symbol_ids = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in metadata["symbols"]]
    if any(len(ids) != 1 for ids in symbol_ids) or [ids[0] for ids in symbol_ids] != metadata["symbol_token_ids"]:
        raise ValueError("Symbol tokenization differs from the activation cache")
    symbol_ids = metadata["symbol_token_ids"]
    attention = blocks[config["writer_layer"]].self_attn
    projector, head_dim = attention.o_proj, int(attention.head_dim)
    if projector.in_features % head_dim or max(heads) >= projector.in_features // head_dim:
        raise ValueError("Selected writer heads do not match the model layout")
    save_json(output / "head_layout.json", {"writer_layer": config["writer_layer"], "heads": heads,
        "num_attention_heads": projector.in_features // head_dim, "head_dim": head_dim,
        "projection_input_dim": projector.in_features, "projection_output_dim": projector.out_features,
        "hook": "self_attn.o_proj.forward_pre_hook", "receiver_window": "answer_start_through_prompt_end",
        "head_cache_space": "selected_pre_o_proj_head_inputs", "trajectory_positions": metadata["positions"]})
    reference = json.loads((source_cache / "baselines.json").read_text())
    natural_heads, baselines = collect_natural_heads(model, tokenizer, config, base_config, tokens, symbol_ids,
        projector, head_dim, heads, cache, output, identity, reference)
    validate_head_hooks(model, tokenizer, config, base_config, tokens, symbol_ids,
        projector, head_dim, heads, output)
    save_json(output / "tokenization.json", tokens)
    trace_inputs = []
    for pair in splits[str(config["seeds"][0])]["test_pairs"][:3]:
        item = dict(pair)
        for role, index in (("base", pair["base_index"]), ("cf", pair["cf_index"])):
            item[role] = {"prompt": inventory[index]["prompt"], "gold": inventory[index]["gold_answer"],
                "input_ids": tokens[index]["input_ids"],
                "input_tokens": tokenizer.convert_ids_to_tokens(tokens[index]["input_ids"]),
                "marker": tokens[index]["marker"], "final_prompt": tokens[index]["final_prompt"],
                "first_generated_position": len(tokens[index]["input_ids"]), "natural_output": baselines[str(index)]}
        trace_inputs.append(item)
    save_json(output / "trace_inputs.json", {"selection": "first_three_test_pairs_of_first_configured_seed",
              "records": trace_inputs})
    if args.phase == "collect-heads":
        return
    windows = np.load(source_cache / "window_activations.npy", mmap_mode="r")
    activations = np.load(source_cache / "activations.npy", mmap_mode="r")
    if list(windows.shape) != metadata["window_shape"] or list(activations.shape) != metadata["shape"]:
        raise ValueError("Activation array shapes differ from source metadata")
    union = sorted({(p["base_index"], p["cf_index"]) for split in splits.values() for p in split["test_pairs"]})
    common = (model, tokenizer, config, base_config, inventory, splits, tokens, symbol_ids,
              windows, activations, natural_heads, baselines, blocks, projector, head_dim,
              heads, union, cache, output, identity)
    for head, scope in ((3, "answer_window"), (3, "marker"), (0, "answer_window")):
        evaluate_condition(*common, name=f"natural_cf_h{head}_{scope}", writer_head=head,
                           donor_heads=natural_heads, donor_rows=[cf for _, cf in union], receiver_scope=scope)
    for layer in config["early_layers"]:
        for position in config["source_positions"]:
            key = f"L{layer}_{position}"
            evaluate_condition(*common, name=f"{key}_early", early_layer=layer, source_position=position,
                capture_induced=True, reference_path=source_output / "patches" / f"{key}.json")
            induced = np.load(cache / f"{key}_early_heads.npy", mmap_mode="r")
            for head in heads:
                evaluate_condition(*common, name=f"{key}_block_h{head}", early_layer=layer,
                    source_position=position, writer_head=head, donor_heads=natural_heads,
                    donor_rows=[base for base, _ in union])
                evaluate_condition(*common, name=f"{key}_transfer_h{head}", writer_head=head,
                    donor_heads=induced, donor_rows=list(range(len(union))))
            summarize_results(output, splits, config, identity)
    summary = summarize_results(output, splits, config, identity)
    if not summary["complete"]:
        raise RuntimeError("Bridge finished with incomplete conditions")
    print("BRIDGE FINISHED peak_gpu_gib", torch.cuda.max_memory_allocated() / 2**30, flush=True)


if __name__ == "__main__":
    main()
