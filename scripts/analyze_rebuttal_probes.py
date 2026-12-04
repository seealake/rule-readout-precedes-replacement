"""Fit matched probes from a completed local rebuttal activation cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from threadpoolctl import threadpool_limits


PARTITIONS = ("train", "val", "test")
_WORKER: dict[str, Any] = {}


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def label_counts(labels: np.ndarray) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in labels).items()))


def validate_splits(prompts: list[dict[str, Any]], splits: dict[str, Any]) -> None:
    if len({sample["prompt"] for sample in prompts}) != len(prompts):
        raise ValueError("Activation rows must correspond to unique prompt strings")
    for seed, split in splits.items():
        seen_indices: set[int] = set()
        seen_groups: set[tuple[Any, ...]] = set()
        for partition in PARTITIONS:
            indices = split[f"{partition}_indices"]
            if len(indices) != len(set(indices)) or not indices:
                raise ValueError(f"Seed {seed}: {partition} must contain distinct, nonempty prompt indices")
            if any(index < 0 or index >= len(prompts) for index in indices):
                raise ValueError(f"Seed {seed}: prompt index outside the cache")
            groups = {tuple(prompts[index]["group_key"]) for index in indices}
            if seen_indices.intersection(indices) or seen_groups.intersection(groups):
                raise ValueError(f"Seed {seed}: train/validation/test input groups overlap")
            seen_indices.update(indices)
            seen_groups.update(groups)
            for pair in split.get(f"{partition}_pairs", []):
                if pair["base_index"] not in indices or pair["cf_index"] not in indices:
                    raise ValueError(f"Seed {seed}: paired endpoints cross the {partition} split")


def prepare_features(
    features: np.ndarray, indices: dict[str, list[int]], *, standardize: bool
) -> tuple[dict[str, np.ndarray], StandardScaler | None]:
    arrays = {name: np.ascontiguousarray(features[indices[name]], dtype=np.float32) for name in PARTITIONS}
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("Non-finite cached features")
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(arrays["train"])
        arrays = {
            name: scaler.transform(array) if len(array) else array
            for name, array in arrays.items()
        }
    return arrays, scaler


def fit_probe(
    arrays: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    *,
    penalty: str,
    c_value: float,
    max_iter: int,
    tolerance: float,
    random_seed: int,
) -> dict[str, Any]:
    encoder = LabelEncoder().fit(labels["train"])
    if len(encoder.classes_) < 2:
        raise ValueError("A rule probe requires at least two training classes")
    encoded = {name: encoder.transform(values) for name, values in labels.items()}
    classifier = LogisticRegression(
        penalty=penalty,
        solver="saga" if penalty == "l1" else "lbfgs",
        C=c_value,
        max_iter=max_iter,
        tol=tolerance,
        random_state=random_seed,
    )
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classifier.fit(arrays["train"], encoded["train"])
    predictions = {
        name: encoder.inverse_transform(classifier.predict(array)).astype(str).tolist() if len(array) else []
        for name, array in arrays.items()
    }
    return {
        "settings": {
            "penalty": penalty,
            "solver": classifier.solver,
            "C": c_value,
            "max_iter": max_iter,
            "tol": tolerance,
            "random_state": random_seed,
        },
        "class_labels": encoder.classes_.astype(str).tolist(),
        "chance": 1.0 / len(encoder.classes_),
        "counts": {name: len(labels[name]) for name in PARTITIONS},
        "label_counts": {name: label_counts(labels[name]) for name in PARTITIONS},
        "accuracy": {
            name: float(np.mean(np.asarray(predictions[name]) == labels[name])) if len(labels[name]) else None
            for name in PARTITIONS
        },
        "predictions": predictions,
        "n_iter": classifier.n_iter_.tolist(),
        "converged": not any(issubclass(item.category, ConvergenceWarning) for item in caught),
        "warnings": [{"category": item.category.__name__, "message": str(item.message)} for item in caught],
        "nonzero_coefficients": int(np.count_nonzero(classifier.coef_)),
        "coefficient_count": int(classifier.coef_.size),
        "fit_seconds": time.monotonic() - start,
    }


def select_regularization(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if any(candidate["accuracy"]["val"] is None for candidate in candidates):
        raise ValueError("Regularization selection requires a nonempty validation set")
    # A validation tie favors stronger regularization; test outcomes never select C.
    return min(candidates, key=lambda row: (-row["accuracy"]["val"], row["settings"]["C"]))


def group_bootstrap(
    values: np.ndarray, groups: list[tuple[Any, ...]], *, draws: int, seed: int
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(groups) or len(values) == 0:
        raise ValueError("Group bootstrap needs one group for every nonempty observation")
    group_indices: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_indices[group].append(index)
    sums = np.asarray([values[indices].sum() for indices in group_indices.values()])
    counts = np.asarray([len(indices) for indices in group_indices.values()])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(counts), size=(draws, len(counts)))
    estimates = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "low": float(low),
        "high": float(high),
        "n_samples": len(values),
        "n_groups": len(counts),
        "draws": draws,
        "seed": seed,
        "resampling_unit": "rule1_prequery_postquery_group",
    }


def conditional_strata(prompts: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], list[int]], list[int]]:
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    excluded = []
    for index, sample in enumerate(prompts):
        query, answer = sample["post_query_input"], sample["gold_answer"]
        # When R1 maps the query to this answer, excluding R1 leaves one legal R2.
        if sample["rule1"][query] == answer:
            excluded.append(index)
        else:
            strata[(query, answer)].append(index)
    return dict(sorted(strata.items())), excluded


def _bootstrap_settings(settings: dict[str, Any], seed: int) -> dict[str, int]:
    derived = int(np.random.SeedSequence([settings["bootstrap_seed"], seed]).generate_state(1)[0])
    return {"draws": settings["bootstrap_samples"], "seed": derived}


def run_global_probes(
    features: np.ndarray, prompts: list[dict[str, Any]], split: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    indices = {name: split[f"{name}_indices"] for name in PARTITIONS}
    labels = {name: np.asarray([prompts[i]["rule2_id"] for i in indices[name]]) for name in PARTITIONS}
    raw, _ = prepare_features(features, indices, standardize=False)
    scaled, scaler = prepare_features(features, indices, standardize=True)
    fit_settings = {
        "max_iter": settings["max_iter"],
        "tolerance": settings["tolerance"],
        "random_seed": settings["probe_seed"],
    }
    raw_fixed = fit_probe(raw, labels, penalty="l1", c_value=settings["fixed_c"], **fit_settings)
    c_values = sorted(set(settings["c_grid"] + [settings["fixed_c"]]))
    l1_fits = [fit_probe(scaled, labels, penalty="l1", c_value=c, **fit_settings) for c in c_values]
    l2_fits = [fit_probe(scaled, labels, penalty="l2", c_value=c, **fit_settings) for c in settings["c_grid"]]
    methods = {
        "raw_l1_fixed": raw_fixed,
        "scaled_l1_fixed": next(row for row in l1_fits if row["settings"]["C"] == settings["fixed_c"]),
        "scaled_l1_tuned": select_regularization([row for row in l1_fits if row["settings"]["C"] in settings["c_grid"]]),
        "scaled_l2_tuned": select_regularization(l2_fits),
    }
    groups = [tuple(prompts[i]["group_key"]) for i in indices["test"]]
    raw_correct = np.asarray(raw_fixed["predictions"]["test"]) == labels["test"]
    bootstrap_settings = _bootstrap_settings(settings, split["split_seed"])
    for name, row in methods.items():
        row["standardized"] = name != "raw_l1_fixed"
        correct = np.asarray(row["predictions"]["test"]) == labels["test"]
        row["test_group_bootstrap95"] = group_bootstrap(correct, groups, **bootstrap_settings)
        row["paired_difference_from_raw_l1"] = group_bootstrap(
            correct.astype(float) - raw_correct.astype(float), groups, **bootstrap_settings
        )
    return {
        "indices": indices,
        "truth": {name: values.tolist() for name, values in labels.items()},
        "methods": methods,
        "regularization_candidates": {"scaled_l1": l1_fits, "scaled_l2": l2_fits},
        "selection": "maximum_validation_accuracy_then_smallest_C; no_refit_on_validation",
        "scaling": {
            "fit_partition": "train",
            "samples_seen": int(scaler.n_samples_seen_),
            "constant_features": int(np.count_nonzero(scaler.var_ == 0)),
        },
    }


def run_conditional_probes(
    features: np.ndarray, prompts: list[dict[str, Any]], split: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    strata, excluded = conditional_strata(prompts)
    partitions = {name: set(split[f"{name}_indices"]) for name in PARTITIONS}
    rows = []
    pooled = {"rule": [], "shuffled": []}
    pooled_indices: list[int] = []
    for stratum_index, ((query, answer), support) in enumerate(strata.items()):
        indices = {name: [i for i in support if i in partitions[name]] for name in PARTITIONS}
        labels = {name: np.asarray([prompts[i]["rule2_id"] for i in indices[name]], dtype=str) for name in PARTITIONS}
        compatible = sorted({prompts[i]["rule2_id"] for i in support})
        row: dict[str, Any] = {
            "query": query,
            "answer": answer,
            "compatible_rule_labels": compatible,
            "chance": 1.0 / len(compatible),
            "indices": indices,
            "label_counts": {name: label_counts(labels[name]) for name in PARTITIONS},
        }
        if not indices["test"]:
            row["status"] = "no_test_samples"
            rows.append(row)
            continue
        if set(labels["train"]) != set(compatible):
            row["status"] = "incomplete_training_class_support"
            rows.append(row)
            continue
        arrays, _ = prepare_features(features, indices, standardize=True)
        fit_settings = {
            "penalty": "l2",
            "c_value": settings["conditional_c"],
            "max_iter": settings["max_iter"],
            "tolerance": settings["tolerance"],
            "random_seed": settings["probe_seed"],
        }
        shuffle_seed = int(np.random.SeedSequence(
            [settings["shuffle_seed"], split["split_seed"], stratum_index]
        ).generate_state(1)[0])
        shuffled_labels = dict(labels)
        shuffled_labels["train"] = np.random.default_rng(shuffle_seed).permutation(labels["train"])
        row["rule_probe"] = fit_probe(arrays, labels, **fit_settings)
        row["shuffled_probe"] = fit_probe(arrays, shuffled_labels, **fit_settings)
        row["shuffle_seed"] = shuffle_seed
        row["status"] = "complete"
        majority = min(compatible, key=lambda label: (-np.count_nonzero(labels["train"] == label), label))
        row["training_majority_label"] = majority
        row["training_majority_test_accuracy"] = float(np.mean(labels["test"] == majority))
        row["test_majority_fraction"] = max(Counter(labels["test"]).values()) / len(labels["test"])
        for method, key in (("rule", "rule_probe"), ("shuffled", "shuffled_probe")):
            pooled[method].extend((np.asarray(row[key]["predictions"]["test"]) == labels["test"]).tolist())
        pooled_indices.extend(indices["test"])
        rows.append(row)
    groups = [tuple(prompts[i]["group_key"]) for i in pooled_indices]
    bootstrap_settings = _bootstrap_settings(settings, split["split_seed"])
    summary: dict[str, Any] = {
        "n_test_scored": len(pooled_indices),
        "test_indices": pooled_indices,
        "excluded_singleton_counts": {
            name: sum(i in partitions[name] for i in excluded) for name in PARTITIONS
        },
        "eligible_counts": {
            name: sum(i in partitions[name] for support in strata.values() for i in support)
            for name in PARTITIONS
        },
    }
    if pooled_indices:
        for method, correct in pooled.items():
            summary[method] = group_bootstrap(np.asarray(correct), groups, **bootstrap_settings)
        summary["paired_rule_minus_shuffled"] = group_bootstrap(
            np.asarray(pooled["rule"], dtype=float) - np.asarray(pooled["shuffled"], dtype=float),
            groups,
            **bootstrap_settings,
        )
    return {"strata": rows, "aggregate": summary, "selection": "fixed_C; no_test_selection"}


def _initialize_worker(cache_dir: str, output_dir: str, identity: str, settings: dict[str, Any]) -> None:
    _WORKER["thread_limiter"] = threadpool_limits(limits=1)
    root = Path(cache_dir)
    _WORKER.update(
        features=np.load(root / "activations.npy", mmap_mode="r", allow_pickle=False),
        prompts=json.loads((root / "prompts.json").read_text()),
        splits=json.loads((root / "splits.json").read_text()),
        metadata=json.loads((root / "metadata.json").read_text()),
        output_dir=Path(output_dir),
        identity=identity,
        settings=settings,
    )


def _run_job(job: tuple[str, str, int, str]) -> dict[str, Any]:
    kind, seed, layer, position = job
    path = _WORKER["output_dir"] / kind / f"seed_{seed}" / f"layer_{layer}" / f"{position}.json"
    task = {"kind": kind, "seed": int(seed), "layer": layer, "position": position}
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["cache_analysis_identity"] != _WORKER["identity"] or stored["task"] != task:
            raise ValueError(f"Cannot resume incompatible analysis: {path}")
        return {"task": task, "resumed": True, "path": str(path)}
    metadata = _WORKER["metadata"]
    features = _WORKER["features"][:, metadata["layers"].index(layer), metadata["positions"].index(position), :]
    start = time.monotonic()
    function = run_global_probes if kind == "probes" else run_conditional_probes
    result = function(features, _WORKER["prompts"], _WORKER["splits"][seed], _WORKER["settings"])
    payload = {
        "cache_analysis_identity": _WORKER["identity"],
        "task": task,
        "analysis_settings": _WORKER["settings"],
        "seconds": time.monotonic() - start,
        "result": result,
    }
    save_json(path, payload)
    return {"task": task, "resumed": False, "seconds": payload["seconds"], "path": str(path)}


def _onsets(rows: list[dict[str, Any]], margin: float) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: row["layer"])
    readable = next((row["layer"] for row in rows if row["test_accuracy"] > row["chance"] + margin), None)
    result: dict[str, Any] = {"readable_onset": readable, "readable_margin": margin, "scanned_layers": [r["layer"] for r in rows]}
    if not rows or rows[0]["layer"] != 0:
        result["half_range_status"] = "missing_layer_zero"
        return result
    baseline = rows[0]["test_accuracy"]
    peak = max(row["test_accuracy"] for row in rows)
    result.update(baseline=baseline, peak=peak, normalized_onsets={})
    for fraction in (0.3, 0.5, 0.7):
        threshold = baseline + fraction * (peak - baseline)
        onset = next((row["layer"] for row in rows if row["test_accuracy"] >= threshold), None) if peak > baseline else None
        result["normalized_onsets"][str(fraction)] = onset
    return result


def aggregate_results(output_dir: Path, identity: str, margin: float) -> None:
    rows = []
    conditional = []
    for path in sorted(output_dir.glob("*/seed_*/layer_*/*.json")):
        payload = json.loads(path.read_text())
        if payload["cache_analysis_identity"] != identity:
            raise ValueError(f"Mixed cache/config identities under {output_dir}: {path}")
        task, result = payload["task"], payload["result"]
        if task["kind"] == "conditional":
            conditional.append({**task, **result["aggregate"]})
            continue
        for method, metrics in result["methods"].items():
            interval = metrics["test_group_bootstrap95"]
            rows.append({
                **task,
                "method": method,
                "train_accuracy": metrics["accuracy"]["train"],
                "validation_accuracy": metrics["accuracy"]["val"],
                "test_accuracy": metrics["accuracy"]["test"],
                "test_n": metrics["counts"]["test"],
                "chance": metrics["chance"],
                "C": metrics["settings"]["C"],
                "converged": metrics["converged"],
                "n_iter_max": max(metrics["n_iter"]),
                "group_bootstrap95_low": interval["low"],
                "group_bootstrap95_high": interval["high"],
            })
    curves: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    aggregate: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        curves[(row["seed"], row["position"], row["method"])].append(row)
        aggregate[(row["layer"], row["position"], row["method"])].append(row)
    summary = {
        "cache_analysis_identity": identity,
        "per_seed_onsets": [
            {"seed": key[0], "position": key[1], "method": key[2], **_onsets(value, margin)}
            for key, value in sorted(curves.items())
        ],
        "aggregate_curves": [
            {
                "layer": key[0], "position": key[1], "method": key[2],
                "mean_test_accuracy": float(np.mean([row["test_accuracy"] for row in value])),
                "seed_values": {str(row["seed"]): row["test_accuracy"] for row in value},
                "n_seeds": len(value),
            }
            for key, value in sorted(aggregate.items())
        ],
        "conditional": conditional,
        "interval_note": "Per-seed intervals resample complete rule/query groups; seeds are reported separately.",
    }
    save_json(output_dir / "summary.json", summary)
    if rows:
        with (output_dir / "probe_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layers", default="all", help="Comma-separated actual layer IDs, or all")
    parser.add_argument("--positions", default="marker", help="Comma-separated metadata position names")
    parser.add_argument("--seeds", default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--conditional-layers", default="", help="Additional conditional true-rule jobs at these layers")
    parser.add_argument("--conditional-only", action="store_true")
    parser.add_argument("--fixed-c", type=float, default=0.1)
    parser.add_argument("--c-grid", default="0.01,0.1,1,10")
    parser.add_argument("--conditional-c", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--probe-seed", type=int, default=0)
    parser.add_argument("--shuffle-seed", type=int, default=2718)
    parser.add_argument("--bootstrap-seed", type=int, default=31415)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--readable-margin", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.max_iter < 1 or args.bootstrap_samples < 1:
        raise ValueError("Workers, iterations, and bootstrap samples must be positive")
    root = args.cache_dir.resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    if not metadata.get("complete", False):
        raise ValueError("Refusing to analyze a cache whose metadata does not mark complete=true")
    prompts = json.loads((root / "prompts.json").read_text())
    splits = json.loads((root / "splits.json").read_text())
    validate_splits(prompts, splits)
    features = np.load(root / "activations.npy", mmap_mode="r", allow_pickle=False)
    if features.ndim != 4 or features.shape[:3] != (len(prompts), len(metadata["layers"]), len(metadata["positions"])):
        raise ValueError("Activation shape does not match prompts/layer/position metadata")
    layers = metadata["layers"] if args.layers == "all" else [int(value) for value in args.layers.split(",")]
    positions = args.positions.split(",")
    seeds = sorted(splits, key=int) if args.seeds == "all" else args.seeds.split(",")
    conditional_layers = [int(value) for value in args.conditional_layers.split(",") if value]
    if not set(layers + conditional_layers) <= set(metadata["layers"]) or not set(positions) <= set(metadata["positions"]):
        raise ValueError("Requested layer/position is absent from cache")
    if not set(seeds) <= set(splits):
        raise ValueError("Requested split seed is absent from cache")
    settings = {
        "fixed_c": args.fixed_c,
        "c_grid": sorted(set(float(value) for value in args.c_grid.split(","))),
        "conditional_c": args.conditional_c,
        "max_iter": args.max_iter,
        "tolerance": args.tolerance,
        "probe_seed": args.probe_seed,
        "shuffle_seed": args.shuffle_seed,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_samples": args.bootstrap_samples,
        "readable_margin": args.readable_margin,
    }
    if min(settings["c_grid"] + [args.fixed_c, args.conditional_c]) <= 0 or args.tolerance <= 0:
        raise ValueError("Regularization strengths and tolerance must be positive")
    stat = (root / "activations.npy").stat()
    provenance = {
        "cache_dir": str(root),
        "file_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in ("metadata.json", "prompts.json", "splits.json")},
        "activations": {"shape": list(features.shape), "dtype": str(features.dtype), "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns},
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "settings": settings,
    }
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    manifest_path = args.output_dir / "analysis_config.json"
    manifest = {"cache_analysis_identity": identity, **provenance}
    if manifest_path.exists() and json.loads(manifest_path.read_text())["cache_analysis_identity"] != identity:
        raise ValueError("Output directory belongs to different cache or analysis settings; use a new output directory")
    save_json(manifest_path, manifest)
    jobs = []
    if not args.conditional_only:
        jobs.extend(("probes", seed, layer, position) for seed in seeds for layer in layers for position in positions)
    jobs.extend(("conditional", seed, layer, position)
                for seed in seeds for layer in conditional_layers for position in positions)
    if not jobs or len(jobs) != len(set(jobs)):
        raise ValueError("Requested jobs must be nonempty and unique")
    with (args.output_dir / "invocations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_unix": time.time(), "workers": args.workers, "jobs": jobs}) + "\n")
    initializer_args = (str(root), str(args.output_dir.resolve()), identity, settings)
    if args.workers == 1:
        _initialize_worker(*initializer_args)
        for index, job in enumerate(jobs, start=1):
            print(json.dumps({"completed": index, "total": len(jobs), **_run_job(job)}), flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=initializer_args,
        ) as pool:
            futures = [pool.submit(_run_job, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                print(json.dumps({"completed": index, "total": len(jobs), **future.result()}), flush=True)
    aggregate_results(args.output_dir, identity, args.readable_margin)


if __name__ == "__main__":
    main()
