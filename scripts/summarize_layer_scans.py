"""Summarize completed local matched layer-scan runs without loading a model."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np


FRACTIONS = (0.3, 0.5, 0.7)
PROBE_METHODS = {"raw_l1_fixed", "scaled_l1_fixed", "scaled_l1_tuned", "scaled_l2_tuned"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def cluster_ratio(
    numerator: list[float] | np.ndarray,
    denominator: list[float] | np.ndarray,
    groups: list[tuple[Any, ...]],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if len(numerator) != len(denominator) or len(numerator) != len(groups) or not len(groups):
        raise ValueError("Cluster ratio requires equally sized, nonempty observations")
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all() or (denominator < 0).any():
        raise ValueError("Cluster ratio requires finite values and nonnegative denominators")
    grouped: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        # The original group is shared across seeds; do not prepend the seed.
        grouped[group].append(index)
    sums = np.asarray([numerator[indices].sum() for indices in grouped.values()])
    counts = np.asarray([denominator[indices].sum() for indices in grouped.values()])
    total = float(denominator.sum())
    result = {
        "numerator": float(numerator.sum()), "denominator": total,
        "value": float(numerator.sum() / total) if total else None,
        "n_observations": len(groups), "n_groups": len(grouped),
        "bootstrap95": None, "bootstrap_draws": draws,
        "resampling_unit": "original_rule1_prequery_postquery_group_shared_across_seeds",
    }
    if total:
        sampled = np.random.default_rng(seed).integers(0, len(grouped), size=(draws, len(grouped)))
        draw_denominators = counts[sampled].sum(axis=1)
        valid = draw_denominators > 0
        estimates = sums[sampled].sum(axis=1)[valid] / draw_denominators[valid]
        result["bootstrap95"] = [float(value) for value in np.quantile(estimates, [0.025, 0.975])]
        result["valid_bootstrap_draws"] = int(valid.sum())
    return result


def wilson_interval(successes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / n
    center = (proportion + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def normalized_onsets(curve: dict[int, float], baseline: float, *, minimum_peak: float | None = None) -> dict[str, Any]:
    if not curve or any(not np.isfinite(value) for value in curve.values()):
        raise ValueError("An onset needs a nonempty finite curve")
    layers = sorted(curve)
    peak = max(curve.values())
    result: dict[str, Any] = {"baseline": baseline, "peak": peak, "onsets": {}, "thresholds": {}}
    if minimum_peak is not None and peak <= minimum_peak:
        result["status"] = "no_effect_above_minimum_peak"
    elif peak <= baseline:
        result["status"] = "no_positive_range_above_baseline"
    else:
        result["status"] = "computed"
    for fraction in FRACTIONS:
        threshold = baseline + fraction * (peak - baseline)
        result["thresholds"][str(fraction)] = threshold
        result["onsets"][str(fraction)] = (
            next((layer for layer in layers if curve[layer] >= threshold), None)
            if result["status"] == "computed" else None
        )
    return result


def curve_summary(curve: dict[int, float], *, kind: str, chance: float = 1 / 6, margin: float = 0.15) -> dict[str, Any]:
    layers = sorted(curve)
    if kind not in ("probe", "replacement"):
        raise ValueError("Unknown curve kind")
    baseline = chance if kind == "probe" else 0.0
    minimum = None if kind == "probe" else 0.05
    primary = normalized_onsets(curve, baseline, minimum_peak=minimum)
    observed = normalized_onsets(curve, curve[0], minimum_peak=minimum) if 0 in curve else {
        "status": "layer_zero_not_measured", "onsets": {str(fraction): None for fraction in FRACTIONS}
    }
    if kind == "probe":
        threshold = chance + margin
        absolute = next((layer for layer in layers if curve[layer] > threshold), None)
    else:
        threshold = 0.5 * max(curve.values())
        absolute = next((layer for layer in layers if curve[layer] >= threshold), None) if max(curve.values()) > 0.05 else None
    return {
        "kind": kind, "layers": layers, "values": {str(layer): curve[layer] for layer in layers},
        "original_criterion_onset": absolute, "original_criterion_threshold": threshold,
        "primary_normalization": "theoretical_probe_chance" if kind == "probe" else "zero_actual_flip_baseline",
        "primary": primary, "observed_L0_sensitivity": observed,
    }


def summarize_observations(rows: list[dict[str, Any]], *, draws: int, seed: int) -> dict[str, Any]:
    groups = [tuple(row["group_key"]) for row in rows]
    base_correct = np.asarray([row["parsed_base"] == row["gold_base"] for row in rows])
    cf_correct = np.asarray([row["parsed_cf"] == row["gold_cf"] for row in rows])
    different = np.asarray([row["gold_base"] != row["gold_cf"] for row in rows])
    both = base_correct & cf_correct
    arrays = {
        "base_accuracy": (base_correct, np.ones(len(rows))),
        "cf_accuracy": (cf_correct, np.ones(len(rows))),
        "base_cf_hit_rate": (np.asarray([row["parsed_base"] == row["gold_cf"] for row in rows]), np.ones(len(rows))),
        "different_target_fraction": (different, np.ones(len(rows))),
        "both_natural_correct_fraction": (both, np.ones(len(rows))),
    }
    if "parsed" in rows[0]:
        flips = np.asarray([row["parsed"] == row["gold_cf"] and row["parsed"] != row["parsed_base"] for row in rows])
        if any(bool(row["flip_to_cf"]) != bool(flip) for row, flip in zip(rows, flips)):
            raise ValueError("Stored flip flags disagree with actual base-to-CF answer changes")
        arrays.update({
            "flip_rate": (flips, np.ones(len(rows))),
            "different_target_flip_rate": (flips & different, different),
            "both_correct_different_target_flip_rate": (flips & different & both, different & both),
            "patched_cf_hit_rate": (np.asarray([row["parsed"] == row["gold_cf"] for row in rows]), np.ones(len(rows))),
            "cf_preferred_rate": (np.asarray([row["margin"] > 0 for row in rows]), np.ones(len(rows))),
            "mean_margin": (np.asarray([row["margin"] for row in rows]), np.ones(len(rows))),
            "mean_margin_change": (np.asarray([row["margin_change"] for row in rows]), np.ones(len(rows))),
        })
    metrics = {name: cluster_ratio(num, den, groups, draws=draws, seed=seed) for name, (num, den) in arrays.items()}
    if "flip_rate" in metrics:
        metrics["flip_rate"]["descriptive_wilson95"] = wilson_interval(
            int(metrics["flip_rate"]["numerator"]), len(rows)
        )
    return {
        "n_observations": len(rows), "n_unique_pairs": len({(r["base_index"], r["cf_index"]) for r in rows}),
        "n_unique_base_prompts": len({row["base_index"] for row in rows}),
        "n_unique_groups": len(set(groups)), "metrics": metrics,
    }


def _check_identity(payload: dict[str, Any], identity: str, path: Path) -> None:
    if payload.get("identity") != identity:
        raise ValueError(f"Experiment identity mismatch: {path}")


def conditional_observations(result: dict, prompts: list[dict], split: dict, seed: int) -> list[dict]:
    rows = []
    test_indices = set(split["test_indices"])
    for stratum in result["strata"]:
        if stratum["status"] != "complete":
            continue
        indices = stratum["indices"]["test"]
        rule_predictions = stratum["rule_probe"]["predictions"]["test"]
        shuffled_predictions = stratum["shuffled_probe"]["predictions"]["test"]
        if len(indices) != len(rule_predictions) or len(indices) != len(shuffled_predictions):
            raise ValueError("Conditional rule prediction counts differ")
        for index, rule_prediction, shuffled_prediction in zip(indices, rule_predictions, shuffled_predictions):
            if index not in test_indices:
                raise ValueError("Conditional probe includes an input outside its held-out split")
            sample = prompts[index]
            if sample["post_query_input"] != stratum["query"] or sample["gold_answer"] != stratum["answer"]:
                raise ValueError("Conditional probe stratum disagrees with query/answer metadata")
            rows.append({
                "seed": seed, "prompt_index": index, "group_key": sample["group_key"],
                "rule_correct": rule_prediction == sample["rule2_id"],
                "shuffled_correct": shuffled_prediction == sample["rule2_id"], "chance": stratum["chance"],
            })
    if len({row["prompt_index"] for row in rows}) != len(rows) or len(rows) != result["aggregate"]["n_test_scored"]:
        raise ValueError("Conditional pooled count does not match distinct scored inputs")
    return rows


def summarize_conditional(rows: list[dict], *, draws: int, seed: int) -> dict:
    if not rows:
        return {"n_observations": 0}
    groups = [tuple(row["group_key"]) for row in rows]
    truth = np.asarray([row["rule_correct"] for row in rows], dtype=float)
    shuffled = np.asarray([row["shuffled_correct"] for row in rows], dtype=float)
    ones = np.ones(len(rows))
    return {
        "n_observations": len(rows), "n_unique_prompts": len({row["prompt_index"] for row in rows}),
        "n_unique_groups": len(set(groups)), "chance": float(np.mean([row["chance"] for row in rows])),
        "rule": cluster_ratio(truth, ones, groups, draws=draws, seed=seed),
        "shuffled": cluster_ratio(shuffled, ones, groups, draws=draws, seed=seed),
        "paired_rule_minus_shuffled": cluster_ratio(truth - shuffled, ones, groups, draws=draws, seed=seed),
    }


def _probe_data(model_root: Path, cache: Path, metadata: dict[str, Any], prompts: list[dict], splits: dict,
                probe_subdir: str, seeds: list[str], expected_layers: list[int], required_positions: list[str],
                draws: int, bootstrap_seed: int):
    probe_root = model_root / probe_subdir
    summary_path = probe_root / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Completed probe summary required: {summary_path}; use --patch-only for patch reporting")
    config = read_json(probe_root / "analysis_config.json")
    for name, expected in config["file_sha256"].items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Probe cache content changed: {name}")
    if Path(config["cache_dir"]).resolve() != cache.resolve():
        raise ValueError("Probe manifest refers to a different cache directory")
    stat = (cache / "activations.npy").stat()
    if stat.st_size != config["activations"]["size"] or stat.st_mtime_ns != config["activations"]["mtime_ns"]:
        raise ValueError("Activation file changed after probe analysis")
    summary = read_json(summary_path)
    analysis_identity = config["cache_analysis_identity"]
    if summary["cache_analysis_identity"] != analysis_identity:
        raise ValueError("Probe summary and manifest identities differ")
    rows, diagnostics = [], []
    curves: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    chance_by_curve = {}
    method_names = set()
    for path in sorted(probe_root.glob("probes/seed_*/layer_*/*.json")):
        payload = read_json(path)
        if payload["cache_analysis_identity"] != analysis_identity:
            raise ValueError(f"Mixed probe analysis identities: {path}")
        task, result = payload["task"], payload["result"]
        if set(result["methods"]) != PROBE_METHODS:
            raise ValueError(f"A matched probe job must contain all four methods: {path}")
        seed = str(task["seed"])
        if seed not in seeds:
            raise ValueError(f"Unexpected probe split seed: {seed}")
        for partition in ("train", "val", "test"):
            if result["indices"][partition] != splits[seed][f"{partition}_indices"]:
                raise ValueError(f"Probe input indices differ from the shared split: {path}")
            truth = [prompts[i]["rule2_id"] for i in result["indices"][partition]]
            if result["truth"][partition] != truth:
                raise ValueError(f"Probe truth labels differ from prompt metadata: {path}")
        for method, value in result["methods"].items():
            if len(value["predictions"]["test"]) != len(result["truth"]["test"]):
                raise ValueError("Probe prediction count differs from test support")
            measured = float(np.mean(np.asarray(value["predictions"]["test"]) == np.asarray(result["truth"]["test"])))
            if abs(measured - value["accuracy"]["test"]) > 1e-12:
                raise ValueError("Probe accuracy disagrees with recorded predictions")
            key = (seed, task["position"], method)
            curves[key][task["layer"]] = measured
            chance_by_curve[key] = value["chance"]
            method_names.add(method)
            rows.append({
                **task, "method": method, "accuracy": value["accuracy"], "C": value["settings"]["C"],
                "converged": value["converged"], "n_iter": value["n_iter"],
                "nonzero_coefficients": value["nonzero_coefficients"], "chance": value["chance"],
                "test_group_bootstrap95": value["test_group_bootstrap95"],
                "paired_difference_from_raw_l1": value["paired_difference_from_raw_l1"],
            })
    for seed in seeds:
        for position in required_positions:
            for method in method_names:
                if not set(expected_layers) <= set(curves.get((seed, position, method), {})):
                    raise ValueError(f"Incomplete probe grid: seed={seed}, position={position}, method={method}")
    if not method_names:
        raise ValueError("Completed probe summary contains no probe jobs")
    for position in sorted({row["position"] for row in rows}):
        for method in sorted(method_names):
            selected = [row for row in rows if row["position"] == position and row["method"] == method]
            diagnostics.append({
                "position": position, "method": method, "n_jobs": len(selected),
                "nonconverged_jobs": [row for row in selected if not row["converged"]],
                "train_at_or_below_chance_jobs": [row for row in selected if row["accuracy"]["train"] <= row["chance"] + 1e-12],
                "zero_coefficient_jobs": [row for row in selected if row["nonzero_coefficients"] == 0],
                "selected_C_counts": dict(sorted(Counter(str(row["C"]) for row in selected).items())),
                "train_accuracy_range": [min(row["accuracy"]["train"] for row in selected),
                                         max(row["accuracy"]["train"] for row in selected)],
            })
    onset_rows = [
        {"seed": int(key[0]), "position": key[1], "method": key[2],
         **curve_summary(curve, kind="probe", chance=chance_by_curve[key], margin=config["settings"]["readable_margin"])}
        for key, curve in sorted(curves.items())
    ]
    conditional_rows: dict[tuple[int, str], list[dict]] = defaultdict(list)
    expected_conditional = {(row["seed"], row["layer"], row["position"]) for row in summary["conditional"]}
    found_conditional = set()
    for path in sorted(probe_root.glob("conditional/seed_*/layer_*/*.json")):
        payload = read_json(path)
        if payload["cache_analysis_identity"] != analysis_identity:
            raise ValueError(f"Conditional probe identity mismatch: {path}")
        task = payload["task"]
        found_conditional.add((task["seed"], task["layer"], task["position"]))
        conditional_rows[(task["layer"], task["position"])].extend(
            conditional_observations(payload["result"], prompts, splits[str(task["seed"])], task["seed"])
        )
    if expected_conditional != found_conditional:
        raise ValueError("Conditional probe summary/files are incomplete or inconsistent")
    return {"analysis_identity": analysis_identity, "settings": config["settings"], "rows": rows,
            "onsets": onset_rows, "fit_diagnostics": diagnostics, "conditional": summary["conditional"],
            "conditional_pooled": [
                {"layer": key[0], "position": key[1], "representation": "full_residual",
                 **summarize_conditional(value, draws=draws, seed=bootstrap_seed)}
                for key, value in sorted(conditional_rows.items())
            ]}


def summarize_geometry(path: Path, identity: str, prompts: list[dict], splits: dict, baselines: dict,
                       *, draws: int, seed: int) -> dict:
    config = read_json(path / "geometry_config.json")
    if config["cache_identity"] != identity:
        raise ValueError("Geometry and replacement experiments use different caches")
    geometry_identity = config["identity"]
    summary = read_json(path / "summary.json")
    _check_identity(summary, geometry_identity, path / "summary.json")
    if set(summary["per_seed"]) != set(splits):
        raise ValueError("Geometry summary does not contain every split seed")
    method_rows: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    conditional_rows: dict[str, list[dict]] = defaultdict(list)
    bases, conditional_per_seed = {}, {}
    for split_seed, split in splits.items():
        folder = path / f"seed_{split_seed}"
        basis = read_json(folder / "basis_summary.json")
        _check_identity(basis, geometry_identity, folder / "basis_summary.json")
        if basis["train_prompt_indices"] != split["train_indices"]:
            raise ValueError("Geometry basis was fitted on a different input split")
        bases[split_seed] = basis
        expected_pairs = [f"{pair['base_index']}:{pair['cf_index']}" for pair in split["test_pairs"]]
        for method in config["methods"]:
            payload = read_json(folder / f"{method}.json")
            _check_identity(payload, geometry_identity, folder / f"{method}.json")
            if not payload["complete"] or set(payload["records"]) != set(expected_pairs):
                raise ValueError(f"Incomplete geometry intervention: seed={split_seed}, method={method}")
            rows = []
            for key, pair in zip(expected_pairs, split["test_pairs"]):
                row = payload["records"][key]
                base, donor = pair["base_index"], pair["cf_index"]
                expected = {**pair, "group_key": prompts[base]["group_key"],
                            "gold_base": prompts[base]["gold_answer"], "gold_cf": prompts[donor]["gold_answer"],
                            "parsed_base": baselines[str(base)]["parsed"], "parsed_cf": baselines[str(donor)]["parsed"]}
                if any(row[key] != value for key, value in expected.items()):
                    raise ValueError("Geometry intervention record differs from the common baseline/split")
                rows.append({**row, "seed": int(split_seed)})
            method_rows[method][split_seed] = rows
        conditional_per_seed[split_seed] = {}
        for basis_name in summary["per_seed"][split_seed]["conditional"]:
            payload = read_json(folder / f"conditional_{basis_name}.json")
            _check_identity(payload, geometry_identity, folder / f"conditional_{basis_name}.json")
            if payload["coordinate_dimension"] != config["rank"]:
                raise ValueError("Projected-plane probe dimension differs from its basis rank")
            rows = conditional_observations(payload["result"], prompts, split, int(split_seed))
            conditional_rows[basis_name].extend(rows)
            conditional_per_seed[split_seed][basis_name] = summarize_conditional(rows, draws=draws, seed=seed)
    interventions = {}
    for method, by_seed in method_rows.items():
        pooled = [row for split_seed in splits for row in by_seed[split_seed]]
        interventions[method] = {
            "per_seed": {split_seed: summarize_observations(rows, draws=draws, seed=seed)
                         for split_seed, rows in by_seed.items()},
            "pooled": summarize_observations(pooled, draws=draws, seed=seed),
        }
    contrasts = {}
    for method, by_seed in method_rows.items():
        if method == "paired_svd":
            continue
        values, groups = [], []
        per_seed = {}
        for split_seed in splits:
            comparator, reference = by_seed[split_seed], method_rows["paired_svd"][split_seed]
            difference = np.asarray([row["flip_to_cf"] for row in comparator], dtype=float) - np.asarray(
                [row["flip_to_cf"] for row in reference], dtype=float)
            block_keys = [tuple(row["group_key"]) for row in comparator]
            per_seed[split_seed] = cluster_ratio(difference, np.ones(len(difference)), block_keys, draws=draws, seed=seed)
            values.extend(difference)
            groups.extend(block_keys)
        contrasts[method] = {"contrast": f"{method}_minus_paired_svd", "per_seed": per_seed,
                             "pooled": cluster_ratio(values, np.ones(len(values)), groups, draws=draws, seed=seed)}
    return {
        "identity": geometry_identity, "cache_identity": identity, "layer": config["layer"], "rank": config["rank"],
        "coordinate_source": config["coordinate_source"], "patch_position": config["patch_position"],
        "basis_fitting_partition": config["basis_fitting_partition"], "selection": config["selection"],
        "basis_summaries": bases, "interventions": interventions, "paired_contrasts": contrasts,
        "conditional_representation": "train_fitted_projected_plane_coordinates",
        "conditional_per_seed": conditional_per_seed,
        "conditional_pooled": {basis: summarize_conditional(rows, draws=draws, seed=seed)
                               for basis, rows in conditional_rows.items()},
        "full_residual_reference": "probes.conditional_pooled; distinct representation from the projected-plane probes",
    }


def summarize_model(model_root: Path, *, draws: int, bootstrap_seed: int, patch_only: bool, probe_subdir: str,
                    geometry_subdir: str = "geometry_L23_rank2", cache_root: Path | None = None) -> dict:
    resolved = read_json(model_root / "resolved_config.json")
    model_name = resolved["model"]
    cache = (cache_root.resolve() / model_name) if cache_root is not None else Path(resolved["cache"])
    metadata_path = cache / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Activation cache metadata not found at {metadata_path}. "
            "Re-running summarize_layer_scans.py requires a local activation cache produced by "
            "scripts/run_matched_layer_scan.py (or pass --cache-root <dir>); frozen paper summaries are "
            "already archived in results/rebuttal_v1/report/."
        )
    metadata = read_json(metadata_path)
    identity = resolved["identity"]
    _check_identity(metadata, identity, cache / "metadata.json")
    if not metadata["complete"]:
        raise ValueError("The activation cache is incomplete")
    inventory = read_json(cache / "prompts.json")
    splits = read_json(cache / "splits.json")
    baselines = read_json(cache / "baselines.json")
    seeds = [str(seed) for seed in resolved["config"]["seeds"]]
    if set(seeds) != set(splits) or len(seeds) != 3:
        raise ValueError("Expected all three configured split seeds")
    spec = resolved["config"]["models"][model_name]
    expected = {(layer, position) for layer in spec["patch_layers"] for position in spec["patch_positions"]}
    expected.update((layer, "marker") for layer in spec["marker_check_layers"])
    all_pairs = {f"{pair['base_index']}:{pair['cf_index']}" for split in splits.values() for pair in split["test_pairs"]}
    baseline_rows = {}
    for seed in seeds:
        baseline_rows[seed] = []
        for pair in splits[seed]["test_pairs"]:
            base, cf = pair["base_index"], pair["cf_index"]
            if inventory[base]["group_key"] != inventory[cf]["group_key"]:
                raise ValueError("Counterfactual donor leaves the held-out input group")
            baseline_rows[seed].append({
                **pair, "seed": int(seed), "group_key": inventory[base]["group_key"],
                "gold_base": inventory[base]["gold_answer"], "gold_cf": inventory[cf]["gold_answer"],
                "parsed_base": baselines[str(base)]["parsed"], "parsed_cf": baselines[str(cf)]["parsed"],
            })
    pooled_baselines = [row for seed in seeds for row in baseline_rows[seed]]
    baseline_summary = {
        "per_seed": {seed: summarize_observations(rows, draws=draws, seed=bootstrap_seed)
                     for seed, rows in baseline_rows.items()},
        "pooled": summarize_observations(pooled_baselines, draws=draws, seed=bootstrap_seed),
        "inventory": {"n": len(inventory), "correct": sum(baselines[str(i)]["parsed"] == item["gold_answer"]
                                                          for i, item in enumerate(inventory))},
    }
    conditions, found = [], set()
    patch_curves: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for path in sorted((model_root / "patches").glob("*.json")):
        payload = read_json(path)
        _check_identity(payload, identity, path)
        if not payload.get("complete") or set(payload["records"]) != all_pairs:
            raise ValueError(f"Incomplete patch condition: {path}")
        condition = (payload["layer"], payload["position"])
        if condition in found:
            raise ValueError(f"Duplicate patch condition: {condition}")
        found.add(condition)
        per_seed, pooled = {}, []
        for seed in seeds:
            rows = []
            for baseline in baseline_rows[seed]:
                key = f"{baseline['base_index']}:{baseline['cf_index']}"
                record = payload["records"][key]
                for name in ("base_index", "cf_index", "group_key", "gold_base", "gold_cf", "parsed_base", "parsed_cf"):
                    if record[name] != baseline[name]:
                        raise ValueError(f"Patch record disagrees with cached baseline: {path}, {key}, {name}")
                rows.append({**record, "seed": int(seed)})
            per_seed[seed] = summarize_observations(rows, draws=draws, seed=bootstrap_seed)
            pooled.extend(rows)
            measured = per_seed[seed]["metrics"]["flip_rate"]
            if measured["numerator"] != payload["per_seed"][seed]["flip_count"]:
                raise ValueError("Stored patch summary disagrees with its sample records")
            patch_curves[(seed, payload["position"])][payload["layer"]] = measured["value"]
        conditions.append({"layer": condition[0], "position": condition[1], "per_seed": per_seed,
                           "pooled": summarize_observations(pooled, draws=draws, seed=bootstrap_seed)})
    if not expected <= found:
        raise ValueError(f"Missing configured patch conditions: {sorted(expected - found)}")
    patch_onsets = [
        {"seed": int(seed), "position": position, **curve_summary(curve, kind="replacement")}
        for (seed, position), curve in sorted(patch_curves.items())
    ]
    result = {
        "experiment_identity": identity, "repo": metadata["repo"], "revision": metadata["revision"],
        "dtype": metadata["dtype"], "quantized": metadata["quantized"], "attention": metadata["attention"],
        "source": "new_grouped_split_rebuttal_v1", "seeds": [int(seed) for seed in seeds],
        "data_sha256": {name: hashlib.sha256((cache / name).read_bytes()).hexdigest()
                        for name in ("prompts.json", "splits.json")},
        "split_sizes": {seed: {name: len(splits[seed][f"{name}_indices"]) for name in ("train", "val", "test")}
                        for seed in seeds},
        "baseline": baseline_summary, "patch_conditions": conditions, "patch_onsets": patch_onsets,
        "configured_comparison_layer": spec["validation_layer"], "cache_path": str(cache),
        "probe_analysis_status": "not_requested_patch_only" if patch_only else "complete",
    }
    if patch_only:
        return result
    positions = ["marker"] + (["final_prompt"] if "final_prompt" in spec["patch_positions"] else [])
    probes = _probe_data(model_root, cache, metadata, inventory, splits, probe_subdir, seeds, spec["probe_layers"], positions,
                         draws, bootstrap_seed)
    result["probes"] = probes
    joint = []
    relations = [("marker", "answer_window", "marker_readout_answer_window_replacement"),
                 ("final_prompt", "final_prompt", "exact_same_final_prompt_token"),
                 ("marker", "marker", "exact_same_marker_token")]
    for read_position, replace_position, description in relations:
        for probe in probes["onsets"]:
            if probe["position"] != read_position:
                continue
            replacement = next((row for row in patch_onsets if row["seed"] == probe["seed"] and row["position"] == replace_position), None)
            if replacement is None:
                continue
            row = {"seed": probe["seed"], "method": probe["method"], "comparison": description,
                   "probe_position": read_position, "replacement_position": replace_position,
                   "probe_layers": probe["layers"], "replacement_layers": replacement["layers"],
                   "original_criteria": {"readout": probe["original_criterion_onset"],
                                         "replacement": replacement["original_criterion_onset"]}}
            for normalization in ("primary", "observed_L0_sensitivity"):
                row[normalization] = {}
                for fraction in map(str, FRACTIONS):
                    read_layer = probe[normalization]["onsets"][fraction]
                    replace_layer = replacement[normalization]["onsets"][fraction]
                    row[normalization][fraction] = {
                        "readout": read_layer, "replacement": replace_layer,
                        "gap": replace_layer - read_layer if read_layer is not None and replace_layer is not None else None,
                        "readout_status": probe[normalization]["status"],
                        "replacement_status": replacement[normalization]["status"],
                    }
            joint.append(row)
    result["joint_onsets"] = joint
    geometry_path = model_root / geometry_subdir
    if geometry_path.exists():
        result["geometry"] = summarize_geometry(geometry_path, identity, inventory, splits, baselines,
                                                 draws=draws, seed=bootstrap_seed)
    return result


def render_text(report: dict[str, Any]) -> str:
    lines = [
        "New grouped-split rebuttal results (not a restatement of the original paper's sample counts).",
        "Model precision, grouped splits and seed-specific prompt counts are recorded below.",
        "Primary normalized onsets use probe chance and zero flip as baselines. Observed-L0 normalization is reported separately.",
        "Confidence intervals below resample original rule/query groups across seeds, retaining repeated observations together.",
        "Pooled Wilson intervals in the JSON are descriptive and do not model cross-seed dependence.",
    ]
    for name, model in report["models"].items():
        lines.extend(["", name + ":"])
        sizes = sorted({tuple(value[key] for key in ("train", "val", "test")) for value in model["split_sizes"].values()})
        lines.append(f"Precision: {model['dtype']}, quantized={model['quantized']}; "
                     f"train/validation/test prompt counts: {sizes}; seeds {sorted(model['seeds'])}.")
        baseline = model["baseline"]["pooled"]
        metrics = baseline["metrics"]
        lines.append(
            f"Natural base/CF correct: {int(metrics['base_accuracy']['numerator'])}/{int(metrics['base_accuracy']['denominator'])} "
            f"and {int(metrics['cf_accuracy']['numerator'])}/{int(metrics['cf_accuracy']['denominator'])}; "
            f"unedited CF-target hits: {int(metrics['base_cf_hit_rate']['numerator'])}/{int(metrics['base_cf_hit_rate']['denominator'])}. "
            f"The {baseline['n_observations']} test observations cover {baseline['n_unique_base_prompts']} unique base prompts, "
            f"{baseline['n_unique_pairs']} unique pairs and {baseline['n_unique_groups']} original groups."
        )
        scan_positions = sorted({condition["position"] for condition in model["patch_conditions"]})
        for position in scan_positions:
            entries = sorted((condition for condition in model["patch_conditions"] if condition["position"] == position),
                             key=lambda row: row["layer"])
            counts = []
            for condition in entries:
                metric = condition["pooled"]["metrics"]["flip_rate"]
                counts.append(f"L{condition['layer']}={int(metric['numerator'])}/{int(metric['denominator'])}")
            lines.append(f"Actual-flip scan, {position}: " + "; ".join(counts) + ".")
        for condition in sorted(model["patch_conditions"], key=lambda row: (row["position"], row["layer"])):
            if condition["layer"] != model["configured_comparison_layer"]:
                continue
            metrics = condition["pooled"]["metrics"]
            value = metrics["flip_rate"]
            low, high = value["bootstrap95"]
            eligible = metrics["different_target_flip_rate"]
            lines.append(
                f"L{condition['layer']} {condition['position']}: actual flips "
                f"\\({int(value['numerator'])}/{int(value['denominator'])}={value['value']:.4f}\\), "
                f"group-bootstrap 95% CI [{low:.4f}, {high:.4f}]; different-target flips "
                f"{int(eligible['numerator'])}/{int(eligible['denominator'])}."
            )
        if model["probe_analysis_status"] != "complete":
            continue
        lines.append(f"Per-seed onset pairs below are ordered as seeds {sorted(model['seeds'])}. "
                     "NR means no onset under that criterion; flat@L0 means no additional range above the initial value, not absence of readable information.")
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in model["joint_onsets"]:
            grouped[(row["comparison"], row["method"])].append(row)
        for (comparison, method), rows in sorted(grouped.items()):
            rows = sorted(rows, key=lambda row: row["seed"])
            def pairs(key: str) -> str:
                def label(row: dict, component: str) -> str:
                    item = row[key]["0.5"]
                    value = item[component]
                    if value is not None:
                        return str(value)
                    if key == "observed_L0_sensitivity" and item[f"{component}_status"] == "no_positive_range_above_baseline":
                        return "flat@L0"
                    return "NR"
                return ", ".join(
                    f"({label(row, 'readout')},{label(row, 'replacement')})"
                    for row in rows
                )
            lines.append(f"{comparison}, {method}: primary half-range {pairs('primary')}; observed-L0 sensitivity {pairs('observed_L0_sensitivity')}.")
        for row in model["probes"]["fit_diagnostics"]:
            lines.append(
                f"Fit diagnostics, {row['position']} {row['method']}: train accuracy range "
                f"{row['train_accuracy_range'][0]:.4f}–{row['train_accuracy_range'][1]:.4f}; "
                f"{len(row['train_at_or_below_chance_jobs'])}/{row['n_jobs']} jobs at/below chance on training; "
                f"{len(row['nonconverged_jobs'])}/{row['n_jobs']} nonconverged; selected C counts {row['selected_C_counts']}."
            )
        for row in model["probes"]["conditional"]:
            if not row["n_test_scored"]:
                continue
            interval = row["rule"]
            lines.append(
                f"Conditional true-rule probe, seed {row['seed']}, L{row['layer']} {row['position']}: "
                f"accuracy {interval['mean']:.4f}, group-bootstrap 95% CI [{interval['low']:.4f}, {interval['high']:.4f}], "
                f"shuffled-label accuracy {row['shuffled']['mean']:.4f}, n={row['n_test_scored']}."
            )
        for row in model["probes"]["conditional_pooled"]:
            if not row["n_observations"]:
                continue
            value = row["rule"]
            lines.append(
                f"Full-residual conditional rule probe, pooled L{row['layer']} {row['position']}: "
                f"{int(value['numerator'])}/{int(value['denominator'])}={value['value']:.4f}, "
                f"group-bootstrap 95% CI [{value['bootstrap95'][0]:.4f}, {value['bootstrap95'][1]:.4f}]; "
                f"shuffle={row['shuffled']['value']:.4f}, chance={row['chance']:.4f}."
            )
        if "geometry" not in model:
            continue
        geometry = model["geometry"]
        lines.append(f"Geometry comparison at L{geometry['layer']}, rank {geometry['rank']}, "
                     f"coordinates={geometry['coordinate_source']}, edit window={geometry['patch_position']}:")
        for method, row in geometry["interventions"].items():
            value = row["pooled"]["metrics"]["flip_rate"]
            lines.append(f"{method}: flips {int(value['numerator'])}/{int(value['denominator'])}={value['value']:.4f}, "
                         f"group-bootstrap 95% CI [{value['bootstrap95'][0]:.4f}, {value['bootstrap95'][1]:.4f}].")
        for method, contrast in geometry["paired_contrasts"].items():
            value = contrast["pooled"]
            lines.append(f"Paired flip-rate difference, {method} minus paired SVD: {value['value']:.4f}, "
                         f"group-bootstrap 95% CI [{value['bootstrap95'][0]:.4f}, {value['bootstrap95'][1]:.4f}].")
        for seed in sorted(geometry["basis_summaries"], key=int):
            basis = geometry["basis_summaries"][seed]
            for comparator, overlap in basis["overlap_with_paired_svd"].items():
                angles = ", ".join(f"{value:.3f}" for value in overlap["principal_angles_degrees"])
                lines.append(f"Seed {seed}, {comparator}/paired-SVD plane overlap: "
                             f"{overlap['mean_squared_overlap']:.6f}; principal angles ({angles}) degrees.")
        lines.append("The following conditional probes use projected plane coordinates; full-residual results are reported separately above.")
        for basis, row in geometry["conditional_pooled"].items():
            value = row["rule"]
            per_seed = ", ".join(f"{geometry['conditional_per_seed'][seed][basis]['rule']['value']:.4f}"
                                 for seed in sorted(geometry["conditional_per_seed"], key=int))
            lines.append(f"{basis} plane conditional rule accuracy by seed: {per_seed}; pooled "
                         f"{int(value['numerator'])}/{int(value['denominator'])}={value['value']:.4f}, "
                         f"group-bootstrap 95% CI [{value['bootstrap95'][0]:.4f}, {value['bootstrap95'][1]:.4f}]; "
                         f"shuffle={row['shuffled']['value']:.4f}, chance={row['chance']:.4f}.")
    return "\n".join(lines) + "\n"


def score_followups(results_root: Path, *, draws: int, seed: int, cache_root: Path | None = None) -> tuple[dict, str]:
    model = results_root / "gemma3_4b_it"

    def _pick(*candidates: Path) -> Path:
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    legacy_dir = _pick(
        results_root / "unscaled_probe_baselines",
        results_root / "legacy_probe_factor_check",
    )
    early_dir = _pick(
        model / "early_pathway",
        model / "bridge",
    )
    paths = {
        "legacy": legacy_dir / "summary.json",
        "bridge": early_dir / "summary.json",
        "readout": early_dir / "readout" / "summary.json",
        "output_rows": model / "output_rows_L23_rank2" / "summary.json",
    }
    data = {name: read_json(path) for name, path in paths.items()}
    if not data["bridge"]["complete"] or not data["output_rows"]["complete"]:
        raise ValueError("Score-condition followups must be complete before reporting")
    if not all(row["test_predictions_reproduced"] for row in data["readout"]["frozen_fit_checks"]):
        raise ValueError("Frozen readout does not reproduce its selected probe")
    cache = (cache_root.resolve() / "gemma3_4b_it") if cache_root is not None else Path(read_json(model / "resolved_config.json")["cache"])
    splits = read_json(cache / "splits.json")
    contrasts = {}
    for method in ("output_rows", "output_rows_normmatched"):
        differences, groups = [], []
        for split_seed, split in splits.items():
            pca = read_json(model / "geometry_L23_rank2" / f"seed_{split_seed}" / "paired_svd.json")["records"]
            rows = read_json(model / "output_rows_L23_rank2" / f"seed_{split_seed}" / f"{method}.json")["records"]
            for pair in split["test_pairs"]:
                key = f"{pair['base_index']}:{pair['cf_index']}"
                if pca[key]["group_key"] != rows[key]["group_key"]:
                    raise ValueError("Output-row and paired-SVD comparisons use different pairs")
                differences.append(int(pca[key]["flip_to_cf"]) - int(rows[key]["flip_to_cf"]))
                groups.append(tuple(pca[key]["group_key"]))
        contrasts[method] = cluster_ratio(differences, np.ones(len(differences)), groups, draws=draws, seed=seed)
    data["paired_svd_minus_output_rows"] = contrasts
    data["sources"] = {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                       for name, path in paths.items()}
    lines = ["Explicit-score-condition followups:",
             (legacy_dir / "factor_summary.txt").read_text(encoding="utf-8").strip(),
             "Early-to-writer tests: m=log p(CF answer)-log p(base answer); all differences below are paired changes in nats."]
    for name, condition in data["bridge"]["conditions"].items():
        row = condition["pooled"]["all"]
        value = row["margin_change"]
        lines.append(f"{name}: flips {row['flip_count']}/{row['n']}; margin change "
                     f"{value['mean']:.4f} [{value['low']:.4f},{value['high']:.4f}].")
    for name, comparisons in data["bridge"]["bridges"].items():
        for contrast, row in comparisons.items():
            value = row["pooled"]["all"]["margin"]
            lines.append(f"{name}, {contrast}: {value['mean']:.4f} "
                         f"[{value['low']:.4f},{value['high']:.4f}] nats.")
    lines.append("Frozen layer-specific probes reuse previously selected C; their original test predictions are reproduced exactly.")
    trajectories = defaultdict(list)
    for row in data["readout"]["pooled_trajectories"]:
        early_layer = int(row["condition"].split("_", 1)[0][1:])
        if row["layer"] >= early_layer:
            trajectories[(row["condition"], row["position"])].append(row)
    for (condition, position), rows in sorted(trajectories.items()):
        rows.sort(key=lambda row: row["layer"])
        values = ", ".join(f"L{row['layer']}:{row['summary']['all']['metrics']['edited_predicts_cf']['mean']:.4f}"
                           for row in rows)
        lines.append(f"CF-rule readout after {condition}, at {position}: {values}.")
    for method, row in data["output_rows"]["pooled"].items():
        interval = row["flip_group_bootstrap95"]
        lines.append(f"Direct output-row control, {method}: {row['flip_count']}/{row['n']}, "
                     f"group-bootstrap 95% CI [{interval['low']:.4f},{interval['high']:.4f}].")
        contrast = contrasts[method]
        lines.append(f"Paired-SVD minus {method}: {contrast['value']:.4f} "
                     f"[{contrast['bootstrap95'][0]:.4f},{contrast['bootstrap95'][1]:.4f}].")
    lines.append("The output-row controls and the previously reported learned answer-centroid comparison are distinct comparisons; both remain in the report.")
    return data, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None,
                        help="Override local activation cache root containing <model>/metadata.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", default="all")
    parser.add_argument("--probe-subdir", default="probe_analysis")
    parser.add_argument("--geometry-subdir", default="geometry_L23_rank2")
    parser.add_argument("--patch-only", action="store_true")
    parser.add_argument("--include-score-followups", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("Bootstrap sample count must be positive")
    names = (sorted(path.name for path in args.results_root.iterdir() if (path / "resolved_config.json").is_file())
             if args.models == "all" else args.models.split(","))
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty, unique model list")
    report = {
        "source": "new_grouped_split_rebuttal_v1", "patch_only": args.patch_only,
        "bootstrap_samples": args.bootstrap_samples, "bootstrap_seed": args.bootstrap_seed,
        "normalization": {"primary_probe": "theoretical class chance", "primary_replacement": 0.0,
                          "sensitivity": "observed L0 values", "fractions": list(FRACTIONS)},
        "interval_policy": "Original input groups are resampled jointly across seeds; all repeated observations are retained. Wilson is descriptive.",
        "models": {name: summarize_model(args.results_root / name, draws=args.bootstrap_samples,
                                          bootstrap_seed=args.bootstrap_seed, patch_only=args.patch_only,
                                          probe_subdir=args.probe_subdir, geometry_subdir=args.geometry_subdir,
                                          cache_root=args.cache_root) for name in names},
    }
    data_signatures = {tuple(sorted(model["data_sha256"].items())) for model in report["models"].values()}
    if len(data_signatures) != 1:
        raise ValueError("The model comparisons use different prompt inventories or data splits")
    extra_text = ""
    if args.include_score_followups:
        report["score_condition_followups"], extra_text = score_followups(
            args.results_root, draws=args.bootstrap_samples, seed=args.bootstrap_seed, cache_root=args.cache_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "report.json", report)
    (args.output_dir / "rebuttal_summary.txt").write_text(render_text(report) + "\n" + extra_text, encoding="utf-8")
    print(json.dumps({"models": names, "report": str(args.output_dir / "report.json"),
                      "text": str(args.output_dir / "rebuttal_summary.txt")}))


if __name__ == "__main__":
    main()
