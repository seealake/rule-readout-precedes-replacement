"""Compare raw output-row directions against the matched subspace edit operator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import yaml

from scripts.run_matched_layer_scan import (
    _is_complete_model_dir,
    check_resources,
    decode_batch,
    digest,
    load_model,
    prepare_tokens,
    save_json,
)
from src.runtime import resolve_model_source
from scripts.run_subspace_semantics import (
    match_norms,
    overlap,
    run_interventions,
    summarize_with_groups,
    svd_basis,
)


METHODS = ("output_rows", "output_rows_normmatched")


def read_output_rows(snapshot: Path, token_ids: list[int], *, tied_embeddings: bool) -> tuple[np.ndarray, dict]:
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = index["weight_map"]
    keys = [key for key in weights if key == "lm_head.weight" or key.endswith(".lm_head.weight")]
    source = "lm_head"
    if not keys:
        if not tied_embeddings:
            raise ValueError("No output head tensor and the model does not declare tied embeddings")
        keys = [key for key in weights if key == "embed_tokens.weight" or key.endswith(".embed_tokens.weight")]
        source = "tied_embeddings"
    if len(keys) != 1:
        raise ValueError(f"Expected one identifiable output matrix, found {keys}")
    key = keys[0]
    shard = snapshot / weights[key]
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt", device="cpu") as handle:
        matrix = handle.get_slice(key)
        shape = matrix.get_shape()
        if len(shape) != 2 or len(set(token_ids)) != len(token_ids):
            raise ValueError("Output matrix must be two-dimensional with distinct selected token IDs")
        if any(index < 0 or index >= shape[0] for index in token_ids):
            raise ValueError("Answer token ID is outside the output matrix")
        rows = np.stack([matrix[index:index + 1].float().numpy()[0] for index in token_ids])
    return rows, {
        "source": source, "tensor_key": key, "shard": shard.name,
        "matrix_shape": shape, "token_ids": token_ids, "tie_word_embeddings": tied_embeddings,
        "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
    }


def make_output_row_edits(deltas: np.ndarray, bases: dict) -> tuple[dict, dict]:
    pca = ((deltas @ bases["paired_svd"]) @ bases["paired_svd"].T).astype(np.float32)
    projected = ((deltas @ bases["output_rows"]) @ bases["output_rows"].T).astype(np.float32)
    matched, scales = match_norms(projected, pca)
    return {
        "paired_svd": pca, "output_rows": projected, "output_rows_normmatched": matched,
    }, {"output_rows": np.ones(len(deltas)), "output_rows_normmatched": scales}


def aggregate(output: Path, reference: Path, splits: dict, settings: dict, identity: str) -> None:
    existing = json.loads((reference / "summary.json").read_text())
    reference_config = json.loads((reference / "geometry_config.json").read_text())
    if existing["identity"] != reference_config["identity"]:
        raise ValueError("Reference geometry summary identity mismatch")
    summary = {
        "identity": identity, "complete": False, "reference_geometry": str(reference),
        "operator": "marker paired delta broadcast across answer window during prefill",
        "row_basis": "centered raw output-matrix rows for the three answer tokens",
        "existing_geometry_pooled": existing["pooled"], "per_seed": {}, "pooled": {},
    }
    pooled = {method: [] for method in METHODS}
    for seed, split in splits.items():
        folder = output / f"seed_{seed}"
        basis = json.loads((folder / "basis_summary.json").read_text())
        if basis["identity"] != identity:
            raise ValueError("Output-row basis identity mismatch")
        old_basis = json.loads((reference / f"seed_{seed}" / "basis_summary.json").read_text())
        row = {
            "output_row_overlap": basis["overlap"],
            "existing_centroid_overlap": old_basis["overlap_with_paired_svd"]["answer_centroids"],
            "existing_interventions": existing["per_seed"][seed]["interventions"],
            "interventions": {},
        }
        for method in METHODS:
            path = folder / f"{method}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            if payload["identity"] != identity:
                raise ValueError("Output-row intervention identity mismatch")
            if payload.get("complete"):
                row["interventions"][method] = payload["summary"]
                pooled[method].extend(
                    payload["records"][f"{pair['base_index']}:{pair['cf_index']}"]
                    for pair in split["test_pairs"]
                )
        summary["per_seed"][seed] = row
    expected = sum(len(split["test_pairs"]) for split in splits.values())
    for method, records in pooled.items():
        if len(records) == expected:
            summary["pooled"][method] = summarize_with_groups(records, settings, 0)
    summary["complete"] = len(summary["pooled"]) == len(METHODS)
    save_json(output / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment/matched_layer_scan.yaml")
    parser.add_argument("--model", default="gemma3_4b_it")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--reference-subdir", default="geometry_L23_rank2")
    parser.add_argument("--output-subdir", default="output_rows_L23_rank2")
    parser.add_argument("--phase", choices=("prepare", "intervene", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    spec = config["models"][args.model]
    parent = Path(config["output_root"]).resolve() / args.model
    reference = parent / args.reference_subdir
    output = parent / args.output_subdir
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(config["cache_root"]).resolve() / args.model
    metadata = json.loads((cache / "metadata.json").read_text())
    previous = json.loads((reference / "geometry_config.json").read_text())
    if not metadata["complete"] or previous["cache_identity"] != metadata["identity"]:
        raise ValueError("A matching completed activation cache and geometry reference are required")
    if (previous["layer"], previous["rank"], previous["model"]) != (args.layer, args.rank, args.model):
        raise ValueError("Layer/rank/model must match the existing paired-SVD comparison")
    if (metadata["repo"], metadata["revision"], metadata["dtype"], metadata["quantized"], metadata["attention"]) != (
        spec["repo"], spec["revision"], "bfloat16", False, "sdpa",
    ):
        raise ValueError("Configured model differs from the bf16/SDPA activation cache")
    inventory = json.loads((cache / "prompts.json").read_text())
    splits = json.loads((cache / "splits.json").read_text())
    analysis = json.loads(Path(previous["analysis_config"]).read_text())
    for name, expected in analysis["file_sha256"].items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Reference analysis data identity mismatch")
    settings = previous["settings"]
    snapshot_str = resolve_model_source(spec, config, is_complete_fn=_is_complete_model_dir)
    if not Path(snapshot_str).is_dir():
        from huggingface_hub import snapshot_download

        snapshot_str = snapshot_download(repo_id=spec["repo"], revision=spec.get("revision"))
    snapshot = Path(snapshot_str)
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    text_config = getattr(model_config, "text_config", model_config)
    tied = bool(getattr(text_config, "tie_word_embeddings", False))
    rows, source = read_output_rows(snapshot, metadata["symbol_token_ids"], tied_embeddings=tied)
    if rows.shape[1] != spec["hidden_size"]:
        raise ValueError("Output rows do not use the model's residual dimension")
    row_basis, singular = svd_basis(rows - rows.mean(axis=0), args.rank)
    dependencies = [Path(__file__), Path(run_interventions.__code__.co_filename), Path(decode_batch.__code__.co_filename)]
    protocol = {
        "cache_identity": metadata["identity"], "reference_geometry_identity": previous["identity"],
        "model": args.model, "layer": args.layer, "rank": args.rank, "methods": list(METHODS),
        "source": source, "symbols": metadata["symbols"], "settings": settings,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in dependencies},
        "output_rows_centered": True, "alpha": 1.0, "coordinate_source": "marker",
        "patch_position": "answer_window", "selection": "fixed_raw_output_rows_and_PCA_norm_match",
    }
    identity = digest(protocol)
    manifest = output / "output_rows_config.json"
    if manifest.exists() and json.loads(manifest.read_text())["identity"] != identity:
        raise ValueError("Output folder belongs to different output-row settings or code")
    save_json(manifest, {"identity": identity, **protocol, "cache_dir": str(cache), "reference": str(reference)})
    np.savez(output / "output_rows.npz", rows=rows, basis=row_basis, singular_values=singular)
    activations = np.load(cache / "activations.npy", mmap_mode="r", allow_pickle=False)
    features = np.ascontiguousarray(
        activations[:, metadata["layers"].index(args.layer), metadata["positions"].index("marker")]
    )
    fitted = {}
    for seed in splits:
        old_folder = reference / f"seed_{seed}"
        if json.loads((old_folder / "basis_summary.json").read_text())["identity"] != previous["identity"]:
            raise ValueError("Reference basis identity mismatch")
        with np.load(old_folder / "bases.npz", allow_pickle=False) as stored:
            pca = stored["paired_svd"]
            centroids = stored["answer_centroids"]
        fitted[seed] = {"paired_svd": pca, "output_rows": row_basis}
        save_json(output / f"seed_{seed}" / "basis_summary.json", {
            "identity": identity, "source": source, "rank": args.rank,
            "overlap": {"paired_svd": overlap(row_basis, pca), "answer_centroids": overlap(row_basis, centroids)},
        })
    if args.phase != "prepare":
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
        baselines = json.loads((cache / "baselines.json").read_text())
        run_interventions(
            model, tokenizer, config, spec, inventory, splits, tokens, metadata["symbol_token_ids"],
            features, baselines, fitted, output, identity, settings, args.layer,
            methods=METHODS, edit_builder=make_output_row_edits,
        )
    aggregate(output, reference, splits, settings, identity)
    print("OUTPUT ROWS FINISHED", args.phase, str(output), flush=True)


if __name__ == "__main__":
    main()
