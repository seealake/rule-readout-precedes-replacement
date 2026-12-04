"""Isolate legacy probe preprocessing and stopping settings using local activations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_probes import fit_probe, prepare_features, save_json
from src.datasets.ruleswitch.generator import generate_disjoint_random_train_test


SOLVER_PROFILES = {"s3_stopping": {"max_iter": 3000, "tolerance": 1e-3},
                   "s7_stopping": {"max_iter": 5000, "tolerance": 1e-4}}
_WORKER: dict[str, Any] = {}


def content_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def reconstruct_s3_style(seed: int) -> tuple[list[dict], list[dict], dict]:
    train, test, metadata = generate_disjoint_random_train_test(
        train_total_samples=990, test_samples=90, split_seed=seed,
        task_version="v2.2", prompt_variant="output", template_variant="t1_current",
    )
    repeated = np.random.default_rng(seed + 991).integers(0, len(train), size=10)
    train = train + [copy.deepcopy(train[int(index)]) for index in repeated]
    metadata.update(mode="disjoint_random_support_with_train_repeats",
                    train_unique_samples=990, train_repeated_samples=10)
    return train, test, metadata


def map_exact_records(records: list[dict], inventory: list[dict]) -> list[int]:
    lookup = {sample["prompt"]: index for index, sample in enumerate(inventory)}
    if len(lookup) != len(inventory):
        raise ValueError("Activation inventory must contain unique prompt strings")
    indices = []
    for row, sample in enumerate(records):
        if sample["prompt"] not in lookup:
            raise ValueError(f"Historical prompt at row {row} has no exact cache match")
        index = lookup[sample["prompt"]]
        if sample["rule2_id"] != inventory[index]["rule2_id"]:
            raise ValueError(f"Historical rule label at row {row} differs from its exact prompt match")
        indices.append(index)
    return indices


def describe_split(train: list[dict], test: list[dict], inventory: list[dict]) -> dict:
    train_indices = map_exact_records(train, inventory)
    test_indices = map_exact_records(test, inventory)
    train_set, test_set = set(train_indices), set(test_indices)
    ordered_inputs = {"train": [(sample["prompt"], sample["rule2_id"]) for sample in train],
                      "test": [(sample["prompt"], sample["rule2_id"]) for sample in test]}
    return {
        "indices": {"train": train_indices, "val": [], "test": test_indices},
        "ordered_prompt_label_hash": content_hash(ordered_inputs),
        "full_records_hash": content_hash({"train": train, "test": test}),
        "n_train": len(train), "n_test": len(test),
        "unique_train_base_prompts": len(train_set), "unique_test_base_prompts": len(test_set),
        "overlap_unique_base_prompts": len(train_set & test_set),
        "test_rows_seen_in_train": sum(index in train_set for index in test_indices),
    }


def build_sources(cache: Path, archive: Path, seeds: list[int]) -> tuple[list[dict], dict, dict]:
    inventory = json.loads((cache / "prompts.json").read_text())
    sources = {}
    datasets = {}
    for seed in seeds:
        train, test, generated_metadata = reconstruct_s3_style(seed)
        reconstructed = describe_split(train, test, inventory)
        reconstructed.update(source_kind="s3_style_reconstruction", seed=seed,
                             generator_metadata=generated_metadata,
                             provenance="Current formal-probe split recipe; not an archived S3 dataset")
        folder = archive / f"seed_{seed}" / "datasets"
        train_path, test_path = folder / "train_pool.json", folder / "test.json"
        archived = describe_split(json.loads(train_path.read_text()), json.loads(test_path.read_text()), inventory)
        archived.update(source_kind="s7_archived_inputs", seed=seed,
                        provenance="Saved Direction-3 input files loaded by the S7/selectivity script",
                        files={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (train_path, test_path)})
        for source in (reconstructed, archived):
            name = f"{source['source_kind']}_seed_{seed}"
            source["dataset_id"] = source["ordered_prompt_label_hash"]
            sources[name] = source
            datasets.setdefault(source["dataset_id"], source["indices"])
    return inventory, sources, datasets


def make_jobs(datasets: dict, layers: list[int]) -> list[dict]:
    return [{"dataset_id": dataset_id, "layer": layer, "standardize": scaled, "solver_profile": solver}
            for dataset_id in sorted(datasets) for layer in layers for scaled in (False, True)
            for solver in SOLVER_PROFILES]


def initialize_worker(cache_dir: str, output_dir: str, identity: str, datasets: dict, settings: dict) -> None:
    _WORKER["thread_limit"] = threadpool_limits(limits=1)
    cache = Path(cache_dir)
    _WORKER.update(features=np.load(cache / "activations.npy", mmap_mode="r", allow_pickle=False),
                   metadata=json.loads((cache / "metadata.json").read_text()),
                   inventory=json.loads((cache / "prompts.json").read_text()),
                   output=Path(output_dir), identity=identity, datasets=datasets, settings=settings)


def run_job(job: dict) -> dict:
    scale_name = "scaled" if job["standardize"] else "raw"
    path = (_WORKER["output"] / "fits" / job["dataset_id"][:12] /
            f"L{job['layer']}_{scale_name}_{job['solver_profile']}.json")
    if path.exists():
        result = json.loads(path.read_text())
        if result["identity"] != _WORKER["identity"] or result["job"] != job:
            raise ValueError("Existing factor result belongs to different inputs or settings")
        return {"job": job, "path": str(path), "resumed": True}
    metadata = _WORKER["metadata"]
    values = _WORKER["features"][:, metadata["layers"].index(job["layer"]),
                                  metadata["positions"].index("marker")]
    indices = _WORKER["datasets"][job["dataset_id"]]
    arrays, scaler = prepare_features(values, indices, standardize=job["standardize"])
    labels = {part: np.asarray([_WORKER["inventory"][i]["rule2_id"] for i in rows], dtype=str)
              for part, rows in indices.items()}
    settings = _WORKER["settings"]
    result = fit_probe(arrays, labels, penalty="l1", c_value=settings["fixed_c"],
                       random_seed=settings["optimization_seed"], **SOLVER_PROFILES[job["solver_profile"]])
    payload = {"identity": _WORKER["identity"], "job": job, "result": result,
               "scaler_samples_seen": int(scaler.n_samples_seen_) if scaler is not None else None}
    save_json(path, payload)
    return {"job": job, "path": str(path), "resumed": False}


def summarize(output: Path, manifest: dict, sources: dict, jobs: list[dict]) -> dict:
    fits = {}
    for job in jobs:
        scale = "scaled" if job["standardize"] else "raw"
        path = output / "fits" / job["dataset_id"][:12] / f"L{job['layer']}_{scale}_{job['solver_profile']}.json"
        payload = json.loads(path.read_text())
        if payload["identity"] != manifest["identity"] or payload["job"] != job:
            raise ValueError("Summary contains mixed factor results")
        fits[(job["dataset_id"], job["layer"], scale, job["solver_profile"])] = payload
    rows = []
    effects = []
    for source_name, source in sources.items():
        for layer in manifest["layers"]:
            cell = {}
            for scale in ("raw", "scaled"):
                for solver in SOLVER_PROFILES:
                    payload = fits[(source["dataset_id"], layer, scale, solver)]
                    result = payload["result"]
                    cell[(scale, solver)] = result["accuracy"]["test"]
                    rows.append({"source": source_name, "source_kind": source["source_kind"],
                                 "seed": source["seed"], "layer": layer, "scaling": scale,
                                 "solver_profile": solver, "dataset_id": source["dataset_id"],
                                 "accuracy": result["accuracy"], "converged": result["converged"],
                                 "n_iter": result["n_iter"], "settings": result["settings"]})
            scale_s3 = cell[("scaled", "s3_stopping")] - cell[("raw", "s3_stopping")]
            scale_s7 = cell[("scaled", "s7_stopping")] - cell[("raw", "s7_stopping")]
            effects.append({"source": source_name, "seed": source["seed"], "layer": layer,
                            "scaling_effect_s3_stopping": scale_s3,
                            "scaling_effect_s7_stopping": scale_s7,
                            "stopping_effect_raw": cell[("raw", "s7_stopping")] - cell[("raw", "s3_stopping")],
                            "stopping_effect_scaled": cell[("scaled", "s7_stopping")] - cell[("scaled", "s3_stopping")],
                            "interaction": scale_s7 - scale_s3})
    equal_inputs = {
        str(seed): sources[f"s3_style_reconstruction_seed_{seed}"]["dataset_id"] ==
                   sources[f"s7_archived_inputs_seed_{seed}"]["dataset_id"]
        for seed in manifest["seeds"]
    }
    result = {"identity": manifest["identity"], "model_provenance": manifest["model_provenance"],
              "sources": sources, "same_ordered_inputs_by_seed": equal_inputs,
              "n_unique_fits": len(fits), "n_source_labeled_rows": len(rows),
              "rows": rows, "paired_factor_effects": effects,
              "purpose": "Matched-input legacy-setting analysis; grouped independent-input results remain separate",
              "independent_reference": manifest["independent_reference"]}
    save_json(output / "summary.json", result)
    lines = [
        "Legacy probe factor check using the existing local bf16 activation cache.",
        f"Model: {manifest['model_provenance']['repo']}; revision: {manifest['model_provenance']['revision']}.",
        "S7 inputs are archived files. S3-style inputs reconstruct the current formal-probe split recipe; they are not an archived S3 dataset.",
        "All cells use marker activations, L1/SAGA, C=0.1 and optimization seed 0.",
        "S3 stopping: max_iter=3000, tol=0.001. S7 stopping: max_iter=5000, tol=0.0001.",
        "The original S3 optimization RNG was unspecified; seed 0 is held fixed here to isolate the compared factors.",
        f"Ordered prompt/label lists agree between the two sources by seed: {equal_inputs}.",
        f"Unique fits: {len(fits)}; source-labeled cells: {len(rows)}. Identical fitting inputs are computed once.",
    ]
    for seed in manifest["seeds"]:
        source = sources[f"s7_archived_inputs_seed_{seed}"]
        lines.append(f"Seed {seed}: train={source['n_train']}, test={source['n_test']}, "
                     f"unique base prompts train/test={source['unique_train_base_prompts']}/{source['unique_test_base_prompts']}; "
                     f"test rows seen in train={source['test_rows_seen_in_train']}/{source['n_test']}.")
    for layer in manifest["layers"]:
        lines.append(f"L{layer} test accuracies, seed order {manifest['seeds']}:")
        for scale in ("raw", "scaled"):
            for solver in SOLVER_PROFILES:
                chosen = [next(row for row in rows if row["source_kind"] == "s7_archived_inputs"
                               and row["seed"] == seed and row["layer"] == layer
                               and row["scaling"] == scale and row["solver_profile"] == solver)
                          for seed in manifest["seeds"]]
                accuracies = [row["accuracy"]["test"] for row in chosen]
                lines.append(f"{scale}, {solver}: " + "/".join(f"{value:.4f}" for value in accuracies) +
                             f"; mean={np.mean(accuracies):.4f}; converged=" +
                             "/".join(str(row["converged"]) for row in chosen) + ".")
    lines.append("Independent grouped-split results are retained separately: " + manifest["independent_reference"] + ".")
    (output / "factor_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/matched_layer_scan/gemma3_4b_it"))
    parser.add_argument("--archive-root", type=Path,
                        default=Path("results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/matched_layer_scan/unscaled_probe_baselines"))
    parser.add_argument("--seeds", default="42,123,777")
    parser.add_argument("--layers", default="5,23")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    layers = [int(value) for value in args.layers.split(",")]
    cache, output = args.cache_dir.resolve(), args.output_dir.resolve()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    metadata = json.loads((cache / "metadata.json").read_text())
    if not metadata["complete"] or metadata["repo"] != "google/gemma-3-4b-it":
        raise ValueError("A complete Gemma 4B cache is required")
    if metadata["dtype"] != "bfloat16" or metadata["quantized"]:
        raise ValueError("This factor analysis uses the recorded unquantized bf16 cache")
    if not set(layers) <= set(metadata["layers"]) or "marker" not in metadata["positions"]:
        raise ValueError("Requested marker layers are not present in the cache")
    _, sources, datasets = build_sources(cache, args.archive_root.resolve(), seeds)
    array = np.load(cache / "activations.npy", mmap_mode="r", allow_pickle=False)
    settings = {"fixed_c": 0.1, "optimization_seed": 0}
    manifest = {
        "cache_dir": str(cache), "seeds": seeds, "layers": layers, "settings": settings,
        "solver_profiles": SOLVER_PROFILES,
        "model_provenance": {name: metadata[name] for name in ("repo", "revision", "dtype", "quantized", "attention")},
        "cache_metadata_hash": hashlib.sha256((cache / "metadata.json").read_bytes()).hexdigest(),
        "cache_prompts_hash": hashlib.sha256((cache / "prompts.json").read_bytes()).hexdigest(),
        "activation_shape": list(array.shape), "activation_dtype": str(array.dtype),
        "activation_mtime_ns": (cache / "activations.npy").stat().st_mtime_ns,
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fit_helper_hash": hashlib.sha256(Path(fit_probe.__code__.co_filename).read_bytes()).hexdigest(),
        "generator_hash": hashlib.sha256(Path(generate_disjoint_random_train_test.__code__.co_filename).read_bytes()).hexdigest(),
        "sources": sources,
        "independent_reference": "results/rebuttal_v1/gemma3_4b_it/probe_analysis/summary.json",
    }
    identity = content_hash(manifest)
    manifest["identity"] = identity
    path = output / "analysis_config.json"
    if path.exists() and json.loads(path.read_text())["identity"] != identity:
        raise ValueError("Output belongs to different cache, input lists or factor settings")
    save_json(path, manifest)
    jobs = make_jobs(datasets, layers)
    init_args = (str(cache), str(output), identity, datasets, settings)
    if args.workers == 1:
        initialize_worker(*init_args)
        for index, job in enumerate(jobs, 1):
            print(json.dumps({"completed": index, "total": len(jobs), **run_job(job)}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=init_args) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), 1):
                print(json.dumps({"completed": index, "total": len(jobs), **future.result()}), flush=True)
    summarize(output, manifest, sources, jobs)
    print("LEGACY FACTOR CHECK COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
