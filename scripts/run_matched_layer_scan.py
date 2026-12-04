"""Offline activation collection and matched counterfactual state replacement."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import yaml

from src.datasets.ruleswitch.evaluate import parse_answer
from src.datasets.ruleswitch.generator import compute_token_positions
from src.datasets.ruleswitch.grouped_protocol import build_canonical_inventory, build_grouped_split
from src.models.hf_wrapper import _get_layers, _is_complete_model_dir, format_chat_prompt, load_model
from src.reporting.statistics import wilson_score_interval
from src.runtime import apply_gpu_memory_limit, resolve_model_source


def _optional_git_commit(repo_root: Path | None = None) -> str | None:
    """Return HEAD commit hash if inside a Git checkout, otherwise None."""
    cwd = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_resources(config: dict, output: Path) -> None:
    if shutil.disk_usage(output).free < config["min_disk_free_gib"] * 2**30:
        raise RuntimeError("Data disk free space is below the configured reserve")
    group = Path("/sys/fs/cgroup")
    if (group / "memory.max").exists():
        limit = (group / "memory.max").read_text().strip()
        used = int((group / "memory.current").read_text())
        if limit != "max" and used > int(limit) * config["max_cgroup_memory_fraction"]:
            raise RuntimeError("Container memory use is above the configured limit")


def batches(items: list[Any], tokens: list[dict], batch_size: int):
    by_length: dict[int, list[Any]] = defaultdict(list)
    for item in items:
        index = item if isinstance(item, int) else item[0]
        by_length[len(tokens[index]["input_ids"])].append(item)
    for group in by_length.values():
        for start in range(0, len(group), batch_size):
            yield group[start : start + batch_size]


@torch.inference_mode()
def decode_batch(model, tokenizer, input_ids: torch.Tensor, symbol_ids: list[int], max_tokens: int) -> list[dict]:
    """Use the same first-valid-symbol stopping rule for every condition."""
    generated: list[list[int]] = [[] for _ in range(len(input_ids))]
    finished = [False] * len(input_ids)
    first_scores = None
    current = input_ids
    for _ in range(max_tokens):
        logits = model(current, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite next-token logits")
        if first_scores is None:
            first_scores = logits.log_softmax(-1)[:, symbol_ids].cpu().numpy()
        next_ids = logits.argmax(-1)
        for row, token in enumerate(next_ids.tolist()):
            if not finished[row]:
                generated[row].append(token)
                finished[row] = bool(parse_answer(tokenizer.decode(generated[row], skip_special_tokens=True)))
        if all(finished):
            break
        # Finished rows are independent; only unfinished rows contribute new output.
        current = torch.cat((current, next_ids[:, None]), dim=1)
    if first_scores is None:
        raise ValueError("max_tokens must be positive")
    records = []
    for row, token_ids in enumerate(generated):
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        records.append({
            "token_ids": token_ids,
            "token_strings": tokenizer.convert_ids_to_tokens(token_ids),
            "text": text,
            "parsed": parse_answer(text),
            "first_symbol_log_probs": first_scores[row].tolist(),
        })
    return records


def prepare_tokens(inventory: list[dict], tokenizer) -> list[dict]:
    records = []
    for sample in inventory:
        text = format_chat_prompt(sample["prompt"], tokenizer)
        ids = tokenizer(text)["input_ids"]
        positions = compute_token_positions(sample["prompt"], tokenizer)
        marker = positions["answer_start"]
        if not 0 <= marker < len(ids):
            raise ValueError("Missing answer marker")
        if positions["seq_len"] != len(ids):
            raise ValueError("Position and forward tokenization disagree")
        records.append({
            "input_ids": ids, "marker": marker, "final_prompt": len(ids) - 1,
            "window_ids": ids[marker:],
            "window_tokens": tokenizer.convert_ids_to_tokens(ids[marker:]),
        })
    for index, sample in enumerate(inventory):
        for cf in sample["cf_indices"]:
            if records[index]["window_ids"] != records[cf]["window_ids"]:
                raise ValueError("Paired answer windows do not have identical token alignment")
    return records


def patch_hook(tokens: list[dict], pairs: list[tuple[int, int]], donor_windows: np.ndarray,
               layer: int, position: str, seq_len: int, calls: list[int] | None = None):
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if calls is not None:
            calls.append(int(hidden.shape[1]))
        if hidden.shape[1] != seq_len:
            return output
        changed = hidden.clone()
        for row, (base, donor) in enumerate(pairs):
            length = len(tokens[donor]["window_ids"])
            if position == "answer_window":
                target = slice(tokens[base]["marker"], seq_len)
                source = donor_windows[donor, layer, :length]
            elif position == "final_prompt":
                target = tokens[base]["final_prompt"]
                source = donor_windows[donor, layer, length - 1]
            elif position == "marker":
                target = tokens[base]["marker"]
                source = donor_windows[donor, layer, 0]
            else:
                raise ValueError(f"Unknown patch position: {position}")
            changed[row, target] = torch.as_tensor(np.array(source), device=hidden.device, dtype=hidden.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed
    return hook


def collect(model, tokenizer, config: dict, spec: dict, inventory: list[dict], splits: dict,
            tokens: list[dict], symbol_ids: list[int], cache: Path, identity: str) -> None:
    metadata_path = cache / "metadata.json"
    baseline_path = cache / "baselines.json"
    baselines = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    if baselines:
        for name in ("activations.npy", "window_activations.npy"):
            if not (cache / name).exists():
                raise FileNotFoundError(f"Progress exists but its activation cache is missing: {cache / name}")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["identity"] != identity:
            raise ValueError("Existing activation cache has a different experiment identity")
        if metadata["complete"]:
            print("CACHE COMPLETE", cache, flush=True)
            return
    n, layers, dim = len(inventory), spec["num_layers"], spec["hidden_size"]
    width = max(len(row["window_ids"]) for row in tokens)
    metadata = {
        "identity": identity, "complete": False, "repo": spec["repo"], "revision": spec["revision"],
        "dtype": "bfloat16", "quantized": False, "attention": "sdpa",
        "layers": list(range(layers)), "positions": ["marker", "final_prompt"],
        "shape": [n, layers, 2, dim], "window_shape": [n, layers, width, dim],
        "symbols": ["X", "Y", "Z"], "symbol_token_ids": symbol_ids,
        "config": config, "versions": {key: importlib.metadata.version(key) for key in
            ("torch", "transformers", "numpy", "scikit-learn", "huggingface-hub")},
        "git_commit": _optional_git_commit(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    save_json(metadata_path, metadata)
    save_json(cache / "prompts.json", inventory)
    save_json(cache / "splits.json", splits)
    save_json(cache / "tokenization.json", tokens)
    arrays = []
    for name, shape in (("activations.npy", (n, layers, 2, dim)),
                        ("window_activations.npy", (n, layers, width, dim))):
        path = cache / name
        array = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+",
                                         dtype=np.float32, shape=shape)
        if tuple(array.shape) != shape:
            raise ValueError("Cache shape mismatch")
        arrays.append(array)
    activations, windows = arrays
    pending = [index for index in range(n) if str(index) not in baselines]
    blocks = _get_layers(model)
    start = time.monotonic()
    for indices in batches(pending, tokens, spec["batch_size"]):
        check_resources(config, cache)
        ids = torch.tensor([tokens[i]["input_ids"] for i in indices], device=model.device)
        handles = []
        for layer, block in enumerate(blocks):
            def capture(_module, _inputs, output, li=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] != ids.shape[1]:
                    return
                for row, index in enumerate(indices):
                    marker = tokens[index]["marker"]
                    tail = hidden[row, marker:].detach().float().cpu().numpy()
                    windows[index, li, :len(tail)] = tail
                    activations[index, li, 0] = tail[0]
                    activations[index, li, 1] = tail[-1]
            handles.append(block.register_forward_hook(capture))
        try:
            output = decode_batch(model, tokenizer, ids, symbol_ids, config["max_new_tokens"])
        finally:
            for handle in handles:
                handle.remove()
        for index, row in zip(indices, output):
            baselines[str(index)] = {**row, "gold": inventory[index]["gold_answer"]}
        activations.flush()
        windows.flush()
        save_json(baseline_path, baselines)
        print(f"COLLECT {len(baselines)}/{n} seconds={time.monotonic()-start:.1f}", flush=True)
    metadata.update(complete=True, collection_seconds=time.monotonic()-start,
                    baseline_correct=sum(r["parsed"] == r["gold"] for r in baselines.values()),
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
    save_json(metadata_path, metadata)
    print("CACHE READY", json.dumps({k: metadata[k] for k in ("baseline_correct", "peak_gpu_gib")}), flush=True)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    flips = sum(r["flip_to_cf"] for r in rows)
    eligible = [r for r in rows if r["gold_base"] != r["gold_cf"]]
    return {
        "n": n, "flip_count": flips, "flip_rate": flips/n,
        "flip_wilson95": wilson_score_interval(flips, n),
        "different_target_n": len(eligible),
        "different_target_flip_count": sum(r["flip_to_cf"] for r in eligible),
        "different_target_flip_rate": sum(r["flip_to_cf"] for r in eligible)/len(eligible) if eligible else None,
        "base_accuracy": sum(r["parsed_base"] == r["gold_base"] for r in rows)/n,
        "cf_accuracy": sum(r["parsed_cf"] == r["gold_cf"] for r in rows)/n,
        "base_cf_hit_rate": sum(r["parsed_base"] == r["gold_cf"] for r in rows)/n,
        "patched_cf_hit_rate": sum(r["parsed"] == r["gold_cf"] for r in rows)/n,
        "cf_preferred_rate": sum(r["margin"] > 0 for r in rows)/n,
        "mean_margin": float(np.mean([r["margin"] for r in rows])),
        "mean_margin_change": float(np.mean([r["margin_change"] for r in rows])),
    }


def validate_model(model, tokenizer, tokens, symbol_ids, config, spec, output):
    """Check batching, lossless cached writes, and first-step-only hook execution."""
    indices = [0, len(tokens)//2, len(tokens)-1]
    reports = []
    for group in batches(indices, tokens, len(indices)):
        ids = torch.tensor([tokens[i]["input_ids"] for i in group], device=model.device)
        layer = _get_layers(model)[spec["validation_layer"]]
        captured = {}
        def capture(_module, _inputs, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if hidden.shape[1] == ids.shape[1]:
                captured["value"] = hidden.detach().clone()
        handle = layer.register_forward_hook(capture)
        try:
            base = decode_batch(model, tokenizer, ids, symbol_ids, config["max_new_tokens"])
        finally:
            handle.remove()
        calls = []
        def identity(_module, _inputs, out):
            hidden = out[0] if isinstance(out, tuple) else out
            calls.append(int(hidden.shape[1]))
            if hidden.shape[1] != ids.shape[1]:
                return out
            value = captured["value"].float().to(hidden.dtype)
            return (value,) + out[1:] if isinstance(out, tuple) else value
        handle = layer.register_forward_hook(identity)
        try:
            patched = decode_batch(model, tokenizer, ids, symbol_ids, config["max_new_tokens"])
        finally:
            handle.remove()
        for left, right in zip(base, patched):
            if left["token_ids"] != right["token_ids"]:
                raise AssertionError("Self replacement changed generated tokens")
            np.testing.assert_allclose(left["first_symbol_log_probs"], right["first_symbol_log_probs"], atol=1e-5)
        for row, index in enumerate(group):
            serial = decode_batch(model, tokenizer, ids[row:row+1], symbol_ids, config["max_new_tokens"])[0]
            if serial["token_ids"] != base[row]["token_ids"]:
                raise AssertionError("Batching changed validation answers")
            reports.append({"index": index, "tokenization": tokens[index], "baseline": base[row],
                            "serial": serial, "self_patch": patched[row], "hook_lengths": calls})
    save_json(output / "validation.json", {"passed": True, "records": reports})
    print("VALIDATION PASSED", flush=True)


def run_patches(model, tokenizer, config, spec, inventory, splits, tokens, symbol_ids, cache, output, identity):
    metadata = json.loads((cache / "metadata.json").read_text())
    if not metadata["complete"] or metadata["identity"] != identity:
        raise ValueError("Patching requires the matching complete activation cache")
    windows = np.load(cache / "window_activations.npy", mmap_mode="r")
    baselines = json.loads((cache / "baselines.json").read_text())
    union = sorted({(p["base_index"], p["cf_index"]) for split in splits.values() for p in split["test_pairs"]})
    conditions = [(li, pos) for li in spec["patch_layers"] for pos in spec["patch_positions"]]
    conditions.extend((li, "marker") for li in spec["marker_check_layers"])
    summary = {"identity": identity, "conditions": {}}
    blocks = _get_layers(model)
    symbols = {symbol: index for index, symbol in enumerate(("X", "Y", "Z"))}
    for li, position in conditions:
        key = f"L{li}_{position}"
        path = output / "patches" / f"{key}.json"
        payload = json.loads(path.read_text()) if path.exists() else {"identity": identity, "records": {}}
        if payload["identity"] != identity:
            raise ValueError("Existing patch records have a different identity")
        records = payload["records"]
        todo = [pair for pair in union if f"{pair[0]}:{pair[1]}" not in records]
        start = time.monotonic()
        for pairs in batches(todo, tokens, spec["batch_size"]):
            check_resources(config, output)
            ids = torch.tensor([tokens[b]["input_ids"] for b, _ in pairs], device=model.device)
            calls = []
            handle = blocks[li].register_forward_hook(patch_hook(tokens, pairs, windows, li, position, ids.shape[1], calls))
            try:
                decoded = decode_batch(model, tokenizer, ids, symbol_ids, config["max_new_tokens"])
            finally:
                handle.remove()
            for (base, cf), result in zip(pairs, decoded):
                base_result, cf_result = baselines[str(base)], baselines[str(cf)]
                gold_base, gold_cf = inventory[base]["gold_answer"], inventory[cf]["gold_answer"]
                b, c = symbols[gold_base], symbols[gold_cf]
                margin = result["first_symbol_log_probs"][c] - result["first_symbol_log_probs"][b]
                old_margin = base_result["first_symbol_log_probs"][c] - base_result["first_symbol_log_probs"][b]
                records[f"{base}:{cf}"] = {
                    **result, "base_index": base, "cf_index": cf,
                    "group_key": inventory[base]["group_key"], "gold_base": gold_base, "gold_cf": gold_cf,
                    "parsed_base": base_result["parsed"], "parsed_cf": cf_result["parsed"],
                    "flip_to_cf": result["parsed"] == gold_cf and result["parsed"] != base_result["parsed"],
                    "margin": margin, "margin_change": margin-old_margin, "hook_lengths": calls,
                }
            save_json(path, payload)
        per_seed = {}
        for seed, split in splits.items():
            rows = [records[f"{p['base_index']}:{p['cf_index']}"] for p in split["test_pairs"]]
            per_seed[seed] = summarize(rows)
        pooled = [records[f"{p['base_index']}:{p['cf_index']}"] for split in splits.values() for p in split["test_pairs"]]
        payload.update(layer=li, position=position, per_seed=per_seed, pooled=summarize(pooled), complete=True)
        save_json(path, payload)
        summary["conditions"][key] = {"per_seed": per_seed, "pooled": payload["pooled"]}
        save_json(output / "patch_summary.json", summary)
        print("PATCH", key, "flips", payload["pooled"]["flip_count"], "/", len(pooled),
              "seconds", round(time.monotonic()-start, 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment/matched_layer_scan.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=("collect", "patch", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    spec = config["models"][args.model]
    output = Path(config["output_root"]).resolve() / args.model
    cache = Path(config["cache_root"]).resolve() / args.model
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    snapshot = resolve_model_source(spec, config, is_complete_fn=_is_complete_model_dir)
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(1)
    check_resources(config, cache)
    free, total = torch.cuda.mem_get_info()
    if free < spec["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient free GPU memory; no competing process will be stopped")
    apply_gpu_memory_limit(config.get("gpu_memory_limit_gib"), total)
    torch.cuda.reset_peak_memory_stats()
    inventory = build_canonical_inventory()
    splits = {str(seed): build_grouped_split(inventory, split_seed=seed, cf_seed=seed+config["cf_seed_offset"])
              for seed in config["seeds"]}
    identity = digest({"spec": spec, "inventory": inventory, "splits": splits,
                       "max_new_tokens": config["max_new_tokens"], "protocol": "bf16_sdpa_prefill_v1"})
    save_json(output / "resolved_config.json", {"identity": identity, "config": config,
              "model": args.model, "snapshot": str(snapshot), "cache": str(cache)})
    print("LOAD LOCAL", str(snapshot), flush=True)
    model, tokenizer = load_model(str(snapshot), dtype="bfloat16", device_map="cuda:0",
                                  load_in_8bit=False, attn_implementation="sdpa",
                                  revision=spec.get("revision"))
    if len(_get_layers(model)) != spec["num_layers"]:
        raise ValueError("Configured layer count differs from the model")
    tokens = prepare_tokens(inventory, tokenizer)
    encoded = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in ("X", "Y", "Z")]
    if any(len(row) != 1 for row in encoded):
        raise ValueError("Canonical answers must be single tokens")
    symbol_ids = [row[0] for row in encoded]
    validate_model(model, tokenizer, tokens, symbol_ids, config, spec, output)
    if args.phase in ("collect", "all"):
        collect(model, tokenizer, config, spec, inventory, splits, tokens, symbol_ids, cache, identity)
    if args.phase in ("patch", "all"):
        run_patches(model, tokenizer, config, spec, inventory, splits, tokens, symbol_ids, cache, output, identity)
    print("FINISHED", args.model, "peak_gpu_gib", torch.cuda.max_memory_allocated()/2**30, flush=True)


if __name__ == "__main__":
    main()
