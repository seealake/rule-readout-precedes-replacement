"""Train-only subspace semantics and matched marker-delta counterfactual edits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

from scripts.analyze_matched_probes import group_bootstrap, run_conditional_probes, validate_splits
from scripts.run_matched_layer_scan import (
    _get_layers,
    _is_complete_model_dir,
    batches,
    check_resources,
    decode_batch,
    digest,
    load_model,
    prepare_tokens,
    save_json,
)
from src.runtime import resolve_model_source


METHODS = (
    "paired_svd", "answer_centroids", "random", "answer_centroids_normmatched",
    "random_normmatched", "unprojected_marker_delta",
)


def svd_basis(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or rank < 1 or rank > min(matrix.shape) or not np.isfinite(matrix).all():
        raise ValueError("A finite matrix and feasible positive rank are required")
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    tolerance = np.finfo(matrix.dtype).eps * max(matrix.shape) * singular[0]
    if np.count_nonzero(singular > tolerance) < rank:
        raise ValueError("The requested subspace exceeds the matrix's numerical rank")
    return vt[:rank].T.astype(np.float32), singular


def fit_bases(features: np.ndarray, inventory: list[dict], split: dict, rank: int, random_seed: int) -> dict:
    train = np.asarray(split["train_indices"], dtype=np.int64)
    pairs = split["train_pairs"]
    members = set(train.tolist())
    if any(p["base_index"] not in members or p["cf_index"] not in members for p in pairs):
        raise ValueError("Basis fitting pairs must stay in the training partition")
    deltas = np.stack([features[p["cf_index"]] - features[p["base_index"]] for p in pairs])
    paired, singular = svd_basis(deltas, rank)
    labels = np.asarray([inventory[i]["gold_answer"] for i in train])
    classes = np.unique(labels)
    if rank > len(classes) - 1:
        raise ValueError("Centered answer means have at most n_classes-1 directions")
    means = np.stack([features[train[labels == label]].mean(axis=0, dtype=np.float64) for label in classes])
    centroids, centroid_singular = svd_basis(means - means.mean(axis=0), rank)
    gaussian = np.random.default_rng(random_seed).normal(size=(features.shape[1], rank))
    random_basis = np.linalg.qr(gaussian, mode="reduced")[0].astype(np.float32)
    return {
        "paired_svd": paired, "answer_centroids": centroids, "random": random_basis,
        "paired_singular_values": singular, "centroid_singular_values": centroid_singular,
        "answer_class_means": means, "answer_labels": classes,
    }


def match_norms(vectors: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(vectors, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if vectors.shape != reference.shape or not np.isfinite(vectors).all() or not np.isfinite(reference).all():
        raise ValueError("Norm matching requires equally shaped finite vectors")
    norms = np.linalg.norm(vectors, axis=1)
    target = np.linalg.norm(reference, axis=1)
    if np.any((norms == 0) & (target != 0)):
        raise ValueError("A zero control direction cannot match a nonzero reference norm")
    scales = np.divide(target, norms, out=np.zeros_like(target), where=norms != 0)
    return (vectors * scales[:, None]).astype(np.float32), scales


def make_edits(deltas: np.ndarray, bases: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    edits = {name: ((deltas @ bases[name]) @ bases[name].T).astype(np.float32)
             for name in ("paired_svd", "answer_centroids", "random")}
    scales = {name: np.ones(len(deltas)) for name in edits}
    for name in ("answer_centroids", "random"):
        edits[name + "_normmatched"], scales[name + "_normmatched"] = match_norms(edits[name], edits["paired_svd"])
    edits["unprojected_marker_delta"] = np.asarray(deltas, dtype=np.float32)
    scales["unprojected_marker_delta"] = np.ones(len(deltas))
    return edits, scales


def overlap(left: np.ndarray, right: np.ndarray) -> dict:
    singular = np.linalg.svd(left.T @ right, compute_uv=False)
    return {
        "mean_squared_overlap": float(np.square(singular).sum() / left.shape[1]),
        "principal_angles_degrees": np.degrees(np.arccos(np.clip(singular, 0, 1))).tolist(),
    }


def delta_hook(tokens: list[dict], indices: list[int], deltas: np.ndarray, seq_len: int, calls: list[int]):
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        calls.append(int(hidden.shape[1]))
        if hidden.shape[1] != seq_len:
            return output
        changes = torch.as_tensor(deltas, device=hidden.device, dtype=hidden.dtype)
        edited = hidden.clone()
        for row, index in enumerate(indices):
            edited[row, tokens[index]["marker"]:] += changes[row]
        return (edited,) + output[1:] if isinstance(output, tuple) else edited
    return hook


def summarize_with_groups(rows: list[dict], settings: dict, seed: int) -> dict:
    from scripts.run_matched_layer_scan import summarize

    summary = summarize(rows)
    bootstrap = {
        "draws": settings["bootstrap_samples"],
        "seed": int(np.random.SeedSequence([settings["bootstrap_seed"], seed]).generate_state(1)[0]),
    }
    groups = [tuple(row["group_key"]) for row in rows]
    summary["flip_group_bootstrap95"] = group_bootstrap(
        np.asarray([row["flip_to_cf"] for row in rows]), groups, **bootstrap,
    )
    summary["margin_group_bootstrap95"] = group_bootstrap(
        np.asarray([row["margin"] for row in rows]), groups, **bootstrap,
    )
    summary["mean_delta_norm"] = float(np.mean([row["delta_norm"] for row in rows]))
    summary["mean_norm_scale"] = float(np.mean([row["norm_scale"] for row in rows]))
    summary["max_norm_scale"] = float(max(row["norm_scale"] for row in rows))
    return summary


def prepare_seed(features, inventory, split, settings, rank, random_seed, output, identity):
    output.mkdir(parents=True, exist_ok=True)
    basis_path = output / "bases.npz"
    if basis_path.exists():
        with np.load(basis_path, allow_pickle=False) as stored:
            bases = {name: stored[name] for name in stored.files}
    else:
        bases = fit_bases(features, inventory, split, rank, random_seed)
        temporary = basis_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **bases)
        temporary.replace(basis_path)
    comparisons = {name: overlap(bases["paired_svd"], bases[name]) for name in ("answer_centroids", "random")}
    save_json(output / "basis_summary.json", {
        "identity": identity, "rank": rank, "random_seed": random_seed,
        "train_prompt_indices": split["train_indices"], "train_pair_count": len(split["train_pairs"]),
        "paired_svd_centered": False, "answer_labels": bases["answer_labels"].tolist(),
        "answer_centroids_centered": True, "overlap_with_paired_svd": comparisons,
        "paired_rank_energy_fraction": float(
            np.square(bases["paired_singular_values"][:rank]).sum()
            / np.square(bases["paired_singular_values"]).sum()
        ),
    })
    for name in ("paired_svd", "answer_centroids", "random"):
        path = output / f"conditional_{name}.json"
        if path.exists():
            if json.loads(path.read_text())["identity"] != identity:
                raise ValueError("Conditional result identity mismatch")
            continue
        coordinates = np.ascontiguousarray(features @ bases[name], dtype=np.float32)
        result = run_conditional_probes(coordinates, inventory, split, settings)
        save_json(path, {"identity": identity, "basis": name, "coordinate_dimension": rank,
                        "features": "base marker residual projected into this train-fitted plane",
                        "result": result})
    return bases


def run_interventions(model, tokenizer, config, spec, inventory, splits, tokens, symbol_ids,
                      features, baselines, fitted, output, identity, settings, layer,
                      *, methods=METHODS, edit_builder=make_edits):
    block = _get_layers(model)[layer]
    symbol_indices = {symbol: index for index, symbol in enumerate(("X", "Y", "Z"))}
    for seed, split in splits.items():
        folder = output / f"seed_{seed}"
        pairs = [(pair["base_index"], pair["cf_index"]) for pair in split["test_pairs"]]
        pair_rows = {pair: index for index, pair in enumerate(pairs)}
        raw = np.stack([features[cf] - features[base] for base, cf in pairs])
        edits, scales = edit_builder(raw, fitted[seed])
        for method in methods:
            path = folder / f"{method}.json"
            payload = json.loads(path.read_text()) if path.exists() else {"identity": identity, "records": {}}
            if payload["identity"] != identity:
                raise ValueError("Intervention result identity mismatch")
            records = payload["records"]
            pending = [pair for pair in pairs if f"{pair[0]}:{pair[1]}" not in records]
            start = time.monotonic()
            for batch in batches(pending, tokens, spec["batch_size"]):
                check_resources(config, output)
                indices = [pair[0] for pair in batch]
                rows = [pair_rows[pair] for pair in batch]
                batch_deltas = edits[method][rows]
                ids = torch.tensor([tokens[index]["input_ids"] for index in indices], device=model.device)
                calls = []
                handle = block.register_forward_hook(delta_hook(tokens, indices, batch_deltas, ids.shape[1], calls))
                try:
                    decoded = decode_batch(model, tokenizer, ids, symbol_ids, config["max_new_tokens"])
                finally:
                    handle.remove()
                for (base, cf), row, prediction in zip(batch, rows, decoded):
                    natural_base, natural_cf = baselines[str(base)], baselines[str(cf)]
                    gold_base, gold_cf = inventory[base]["gold_answer"], inventory[cf]["gold_answer"]
                    b, c = symbol_indices[gold_base], symbol_indices[gold_cf]
                    margin = prediction["first_symbol_log_probs"][c] - prediction["first_symbol_log_probs"][b]
                    baseline_margin = natural_base["first_symbol_log_probs"][c] - natural_base["first_symbol_log_probs"][b]
                    records[f"{base}:{cf}"] = {
                        **prediction, "base_index": base, "cf_index": cf,
                        "group_key": inventory[base]["group_key"], "gold_base": gold_base, "gold_cf": gold_cf,
                        "parsed_base": natural_base["parsed"], "parsed_cf": natural_cf["parsed"],
                        "flip_to_cf": prediction["parsed"] == gold_cf and prediction["parsed"] != natural_base["parsed"],
                        "margin": margin, "margin_change": margin - baseline_margin, "hook_lengths": calls,
                        "full_marker_delta_norm": float(np.linalg.norm(raw[row])),
                        "pca_projected_delta_norm": float(np.linalg.norm(edits["paired_svd"][row])),
                        "delta_norm": float(np.linalg.norm(edits[method][row])),
                        "norm_scale": float(scales[method][row]),
                    }
                save_json(path, payload)
            ordered = [records[f"{base}:{cf}"] for base, cf in pairs]
            payload.update(complete=True, layer=layer, method=method, alpha=1.0,
                           operator="marker paired delta broadcast from answer_start through prompt end during prefill",
                           delta_norm_precision="float32 before conversion to model bfloat16",
                           summary=summarize_with_groups(ordered, settings, int(seed)))
            save_json(path, payload)
            print("GEOMETRY", seed, method, "flips", payload["summary"]["flip_count"],
                  "/", len(ordered), "seconds", round(time.monotonic() - start, 1), flush=True)


def aggregate(output, identity, splits, settings, full_residual_reference, layer, analysis_identity):
    summary = {"identity": identity, "full_residual_conditional_reference": str(full_residual_reference),
               "per_seed": {}, "pooled": {}, "interval_note": "Resampling uses rule1/prequery/postquery groups."}
    pooled = {method: [] for method in METHODS}
    for seed, split in splits.items():
        folder = output / f"seed_{seed}"
        row = {"conditional": {}, "interventions": {}}
        reference_path = full_residual_reference / f"seed_{seed}" / f"layer_{layer}" / "marker.json"
        if reference_path.exists():
            reference = json.loads(reference_path.read_text())
            if reference["cache_analysis_identity"] != analysis_identity:
                raise ValueError("Full-residual conditional reference has different analysis settings")
            row["full_residual_conditional"] = reference["result"]["aggregate"]
        else:
            row["full_residual_conditional"] = {"status": "not_available", "path": str(reference_path)}
        for basis in ("paired_svd", "answer_centroids", "random"):
            payload = json.loads((folder / f"conditional_{basis}.json").read_text())
            row["conditional"][basis] = payload["result"]["aggregate"]
        for method in METHODS:
            path = folder / f"{method}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            if payload["identity"] != identity:
                raise ValueError("Mixed geometry result identities")
            if not payload.get("complete", False):
                continue
            row["interventions"][method] = payload["summary"]
            pooled[method].extend(payload["records"][f"{p['base_index']}:{p['cf_index']}"] for p in split["test_pairs"])
        summary["per_seed"][seed] = row
    for method, records in pooled.items():
        if len(records) == sum(len(split["test_pairs"]) for split in splits.values()):
            summary["pooled"][method] = summarize_with_groups(records, settings, 0)
    save_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment/matched_layer_scan.yaml")
    parser.add_argument("--model", default="gemma3_4b_it")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-subdir")
    parser.add_argument("--analysis-config", type=Path)
    parser.add_argument("--phase", choices=("analyze", "intervene", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    spec = config["models"][args.model]
    parent = Path(config["output_root"]).resolve() / args.model
    output = parent / (args.output_subdir or f"geometry_L{args.layer}_rank{args.rank}")
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(config["cache_root"]).resolve() / args.model
    metadata = json.loads((cache / "metadata.json").read_text())
    if not metadata["complete"] or metadata["repo"] != spec["repo"] or metadata["revision"] != spec["revision"]:
        raise ValueError("Geometry requires a complete cache for the configured model revision")
    if (metadata["dtype"], metadata["quantized"], metadata["attention"]) != ("bfloat16", False, "sdpa"):
        raise ValueError("Geometry requires the matching unquantized bf16/SDPA cache")
    if args.layer not in metadata["layers"] or args.rank < 1:
        raise ValueError("Invalid geometry layer/rank")
    inventory = json.loads((cache / "prompts.json").read_text())
    splits = json.loads((cache / "splits.json").read_text())
    validate_splits(inventory, splits)
    analysis_path = args.analysis_config or parent / "probe_analysis" / "analysis_config.json"
    analysis = json.loads(analysis_path.read_text())
    for name, expected in analysis["file_sha256"].items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Probe settings reference a different cache")
    settings = analysis["settings"]
    protocol = {
        "cache_identity": metadata["identity"], "model": args.model, "layer": args.layer, "rank": args.rank,
        "random_seed": args.random_seed, "methods": list(METHODS), "settings": settings,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "conditional_analyzer_sha256": hashlib.sha256(Path(run_conditional_probes.__code__.co_filename).read_bytes()).hexdigest(),
        "coordinate_source": "marker", "patch_position": "answer_window", "alpha": 1.0,
        "paired_svd_centered": False, "basis_fitting_partition": "train", "selection": "fixed_comparators",
    }
    identity = digest(protocol)
    manifest_path = output / "geometry_config.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["identity"] != identity:
        raise ValueError("Output directory belongs to different geometry settings/code")
    save_json(manifest_path, {"identity": identity, **protocol, "cache_dir": str(cache), "analysis_config": str(analysis_path)})
    activations = np.load(cache / "activations.npy", mmap_mode="r", allow_pickle=False)
    features = np.ascontiguousarray(activations[:, metadata["layers"].index(args.layer), metadata["positions"].index("marker")])
    fitted = {}
    with threadpool_limits(limits=1):
        for seed, split in splits.items():
            fitted[seed] = prepare_seed(features, inventory, split, settings, args.rank, args.random_seed,
                                        output / f"seed_{seed}", identity)
    if args.phase != "analyze":
        snapshot = resolve_model_source(spec, config, is_complete_fn=_is_complete_model_dir)
        torch.set_num_threads(config["torch_threads"])
        torch.set_num_interop_threads(1)
        check_resources(config, output)
        free, total = torch.cuda.mem_get_info()
        if free < spec["min_free_gpu_gib"] * 2**30:
            raise RuntimeError("Insufficient free GPU memory")
        from src.runtime import apply_gpu_memory_limit

        apply_gpu_memory_limit(config.get("gpu_memory_limit_gib"), total)
        model, tokenizer = load_model(str(snapshot), dtype="bfloat16", device_map="cuda:0",
                                      load_in_8bit=False, attn_implementation="sdpa",
                                      revision=spec.get("revision"))
        tokens = prepare_tokens(inventory, tokenizer)
        if tokens != json.loads((cache / "tokenization.json").read_text()):
            raise ValueError("Current tokenizer differs from the activation cache")
        symbol_ids = metadata["symbol_token_ids"]
        baselines = json.loads((cache / "baselines.json").read_text())
        run_interventions(model, tokenizer, config, spec, inventory, splits, tokens, symbol_ids,
                          features, baselines, fitted, output, identity, settings, args.layer)
    aggregate(output, identity, splits, settings, parent / "probe_analysis" / "conditional",
              args.layer, analysis["cache_analysis_identity"])
    print("GEOMETRY FINISHED", args.phase, output, flush=True)


if __name__ == "__main__":
    main()
