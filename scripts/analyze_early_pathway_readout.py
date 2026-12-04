"""Track early-edit rule evidence with refitted, previously selected frozen probes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import warnings

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from scripts.analyze_matched_probes import group_bootstrap, prepare_features, save_json


POSITIONS = ("marker", "final_prompt")
METRICS = ("base_rule_margin", "cf_rule_margin", "edited_rule_margin", "induced_cf_evidence",
           "edited_minus_cf_margin", "base_predicts_base", "base_predicts_cf", "cf_predicts_cf",
           "edited_predicts_base", "edited_predicts_cf", "edited_rule_flip_to_cf")
_WORKER = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def refit_selected_probe(features, prompts, split, saved_result):
    indices = {name: split[f"{name}_indices"] for name in ("train", "val", "test")}
    arrays, scaler = prepare_features(features, indices, standardize=True)
    truth = {name: np.asarray([prompts[i]["rule2_id"] for i in ids], dtype=str) for name, ids in indices.items()}
    encoder = LabelEncoder().fit(truth["train"])
    if encoder.classes_.tolist() != saved_result["class_labels"] or not saved_result["standardized"]:
        raise ValueError("Frozen probe labels or scaling differ from the selected result")
    classifier = LogisticRegression(**saved_result["settings"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classifier.fit(arrays["train"], encoder.transform(truth["train"]))
    predicted = encoder.inverse_transform(classifier.predict(arrays["test"])).astype(str).tolist()
    if predicted != saved_result["predictions"]["test"]:
        raise AssertionError("Refitted frozen probe does not reproduce the recorded test predictions")
    return classifier, scaler, encoder, {
        "selected_settings": saved_result["settings"], "test_predictions_reproduced": True,
        "test_accuracy": float(np.mean(np.asarray(predicted) == truth["test"])),
        "n_iter": classifier.n_iter_.tolist(),
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        "scaler_fit_samples": int(scaler.n_samples_seen_),
    }


def log_probabilities(classifier, scaler, values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Bridge readout requires finite activations")
    scores = np.asarray(classifier.decision_function(scaler.transform(values)), dtype=np.float64)
    if scores.ndim == 1:
        scores = np.column_stack((np.zeros(len(scores)), scores))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite probe decision scores")
    return scores - logsumexp(scores, axis=1, keepdims=True)


def require_complete_bridge(output):
    summary = json.loads((output / "summary.json").read_text())
    resolved = json.loads((output / "resolved_config.json").read_text())
    if not summary["complete"] or summary["identity"] != resolved["identity"]:
        raise ValueError("Readout analysis requires the complete matching bridge result")
    return resolved


def summarize_rows(rows, settings):
    result = {}
    for name, selected in (("all", rows), ("different_answer", [r for r in rows if r["gold_base"] != r["gold_cf"]]),
                           ("same_answer", [r for r in rows if r["gold_base"] == r["gold_cf"]])):
        if not selected:
            result[name] = {"n": 0}
            continue
        groups = [tuple(row["group_key"]) for row in selected]
        result[name] = {"n": len(selected), "metrics": {
            metric: group_bootstrap(np.array([row[metric] for row in selected]), groups,
                                    draws=settings["bootstrap_samples"], seed=settings["bootstrap_seed"])
            for metric in METRICS}}
    return result


def initialize_worker(cache_dir, bridge_cache_dir, probe_dir, output_dir, identity, layers, conditions, settings):
    _WORKER["thread_limit"] = threadpool_limits(limits=1)
    cache, bridge_cache = Path(cache_dir), Path(bridge_cache_dir)
    prompts = json.loads((cache / "prompts.json").read_text())
    splits = json.loads((cache / "splits.json").read_text())
    union = sorted({(p["base_index"], p["cf_index"]) for split in splits.values() for p in split["test_pairs"]})
    _WORKER.update(
        cache=np.load(cache / "activations.npy", mmap_mode="r", allow_pickle=False),
        metadata=json.loads((cache / "metadata.json").read_text()), prompts=prompts, splits=splits,
        union=union, pair_rows={pair: i for i, pair in enumerate(union)},
        traces={name: np.load(bridge_cache / f"{name}_traces.npy", mmap_mode="r", allow_pickle=False)
                for name in conditions},
        probe_dir=Path(probe_dir), output=Path(output_dir), identity=identity, layers=layers,
        conditions=conditions, settings=settings,
    )


def run_job(job):
    seed, layer, position = job["seed"], job["layer"], job["position"]
    path = _WORKER["output"] / f"seed_{seed}" / f"L{layer}_{position}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["identity"] != _WORKER["identity"] or existing["job"] != job:
            raise ValueError("Existing readout result has a different protocol")
        return {"path": str(path), "job": job, "resumed": True}
    metadata, split, prompts = _WORKER["metadata"], _WORKER["splits"][str(seed)], _WORKER["prompts"]
    features = np.asarray(_WORKER["cache"][:, metadata["layers"].index(layer), metadata["positions"].index(position)])
    probe_path = _WORKER["probe_dir"] / "probes" / f"seed_{seed}" / f"layer_{layer}" / f"{position}.json"
    original = json.loads(probe_path.read_text())
    if original["result"]["indices"] != {name: split[f"{name}_indices"] for name in ("train", "val", "test")}:
        raise ValueError("Frozen probe and bridge use different input splits")
    fitted, scaler, encoder, fit_metadata = refit_selected_probe(
        features, prompts, split, original["result"]["methods"]["scaled_l1_tuned"])
    pairs = [(p["base_index"], p["cf_index"]) for p in split["test_pairs"]]
    base = np.array([p[0] for p in pairs]); cf = np.array([p[1] for p in pairs])
    base_labels = encoder.transform([prompts[i]["rule2_id"] for i in base])
    cf_labels = encoder.transform([prompts[i]["rule2_id"] for i in cf])
    columns = np.arange(len(pairs))
    base_probs = log_probabilities(fitted, scaler, features[base])
    cf_probs = log_probabilities(fitted, scaler, features[cf])
    base_margin = base_probs[columns, cf_labels] - base_probs[columns, base_labels]
    cf_margin = cf_probs[columns, cf_labels] - cf_probs[columns, base_labels]
    base_predictions, cf_predictions = base_probs.argmax(1), cf_probs.argmax(1)
    result = {}
    trace_rows = [_WORKER["pair_rows"][pair] for pair in pairs]
    for condition in _WORKER["conditions"]:
        trace = _WORKER["traces"][condition]
        edited = np.asarray(trace[trace_rows, _WORKER["layers"].index(layer), POSITIONS.index(position)])
        early_layer = int(condition.split("_", 1)[0][1:])
        source = condition.removeprefix(f"L{early_layer}_").removesuffix("_early")
        if layer == early_layer and (source == "answer_window" or position == "marker"):
            if not np.array_equal(edited, features[cf]):
                raise AssertionError("Captured early readout does not equal its explicit counterfactual replacement")
        edited_probs = log_probabilities(fitted, scaler, edited)
        edited_margin = edited_probs[columns, cf_labels] - edited_probs[columns, base_labels]
        edited_predictions = edited_probs.argmax(1)
        rows = []
        for j, (base_index, cf_index) in enumerate(pairs):
            rows.append({
                "base_index": base_index, "cf_index": cf_index, "group_key": prompts[base_index]["group_key"],
                "rule_base": prompts[base_index]["rule2_id"], "rule_cf": prompts[cf_index]["rule2_id"],
                "gold_base": prompts[base_index]["gold_answer"], "gold_cf": prompts[cf_index]["gold_answer"],
                "base_rule_margin": float(base_margin[j]), "cf_rule_margin": float(cf_margin[j]),
                "edited_rule_margin": float(edited_margin[j]),
                "induced_cf_evidence": float(edited_margin[j] - base_margin[j]),
                "edited_minus_cf_margin": float(edited_margin[j] - cf_margin[j]),
                "base_predicts_base": bool(base_predictions[j] == base_labels[j]),
                "base_predicts_cf": bool(base_predictions[j] == cf_labels[j]),
                "cf_predicts_cf": bool(cf_predictions[j] == cf_labels[j]),
                "edited_predicts_base": bool(edited_predictions[j] == base_labels[j]),
                "edited_predicts_cf": bool(edited_predictions[j] == cf_labels[j]),
                "edited_rule_flip_to_cf": bool(edited_predictions[j] == cf_labels[j] and base_predictions[j] != cf_labels[j]),
            })
        result[condition] = {"records": rows, "summary": summarize_rows(rows, _WORKER["settings"])}
    save_json(path, {"identity": _WORKER["identity"], "job": job, "fit": fit_metadata,
                     "probe_source": str(probe_path), "conditions": result})
    coefficient_path = path.with_suffix(".npz")
    np.savez(coefficient_path, coefficients=fitted.coef_, intercept=fitted.intercept_,
             scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, rule_labels=encoder.classes_)
    return {"path": str(path), "job": job, "resumed": False}


def aggregate(output, identity, jobs, conditions, settings):
    combined = {}
    fits = []
    for job in jobs:
        path = output / f"seed_{job['seed']}" / f"L{job['layer']}_{job['position']}.json"
        data = json.loads(path.read_text())
        if data["identity"] != identity or data["job"] != job:
            raise ValueError("Mixed readout result identities")
        fits.append({**job, **data["fit"]})
        for condition in conditions:
            key = (condition, job["layer"], job["position"])
            combined.setdefault(key, []).extend(data["conditions"][condition]["records"])
    rows = [{"condition": condition, "layer": layer, "position": position,
             "summary": summarize_rows(records, settings)}
            for (condition, layer, position), records in sorted(combined.items())]
    summary = {"identity": identity, "frozen_fit_checks": fits, "pooled_trajectories": rows,
               "rule_margin": "log P(rule_CF|state) - log P(rule_base|state)",
               "comparison": "Compare B, CF and E within the same layer-specific frozen probe",
               "refit": "Selected scaled_l1_tuned settings; original train rows only; no retuning",
               "bootstrap_unit": "original rule1/prequery/postquery group across seeds"}
    save_json(output / "summary.json", summary)
    lines = ["Frozen-probe trajectories of early interventions.",
             "Each previously selected standardized L1 probe is refitted on its original training rows; original test predictions must match exactly.",
             "Rule margin is log P(CF rule) minus log P(base rule). Compare natural B, natural CF and edited E within each layer-specific probe."]
    for row in rows:
        metrics = row["summary"]["all"]["metrics"]
        change = metrics["induced_cf_evidence"]
        lines.append(f"{row['condition']}, L{row['layer']} {row['position']}: "
                     f"B/CF/E rule margins={metrics['base_rule_margin']['mean']:.4f}/"
                     f"{metrics['cf_rule_margin']['mean']:.4f}/{metrics['edited_rule_margin']['mean']:.4f}; "
                     f"E-B={change['mean']:.4f} [{change['low']:.4f},{change['high']:.4f}]; "
                     f"E predicts CF/base={metrics['edited_predicts_cf']['mean']:.4f}/"
                     f"{metrics['edited_predicts_base']['mean']:.4f}.")
    (output / "readout_summary.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-dir", type=Path, default=Path("runs/matched_layer_scan/gemma3_4b_it/early_pathway"))
    parser.add_argument("--probe-dir", type=Path, default=Path("runs/matched_layer_scan/gemma3_4b_it/probe_analysis"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/matched_layer_scan/gemma3_4b_it/early_pathway/readout"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    bridge = args.bridge_dir.resolve()
    resolved = require_complete_bridge(bridge)
    config = resolved["config"]
    cache, bridge_cache = Path(resolved["source_cache"]), Path(config["cache_dir"]).resolve()
    metadata = json.loads((cache / "metadata.json").read_text())
    if not metadata["complete"] or metadata["identity"] != resolved["cache_identity"]:
        raise ValueError("Bridge and natural cache identities differ")
    probe_dir = args.probe_dir.resolve()
    analysis = json.loads((probe_dir / "analysis_config.json").read_text())
    for name, expected in analysis["file_sha256"].items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen probes refer to different cached inputs")
    layers = config["trajectory_layers"]
    conditions = [f"L{layer}_{position}_early" for layer in config["early_layers"] for position in config["source_positions"]]
    splits = json.loads((cache / "splits.json").read_text())
    union = sorted({(p["base_index"], p["cf_index"]) for split in splits.values() for p in split["test_pairs"]})
    array_metadata = {}
    for condition in conditions:
        result = json.loads((bridge / "conditions" / f"{condition}.json").read_text())
        if not result["complete"] or result["identity"] != resolved["identity"]:
            raise ValueError("Early condition is incomplete or belongs to another bridge")
        if set(result["records"]) != {f"{b}:{c}" for b, c in union}:
            raise ValueError("Early condition and split union differ")
        path = bridge_cache / f"{condition}_traces.npy"
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        expected_shape = (len(union), len(layers), len(POSITIONS), metadata["shape"][-1])
        if values.shape != expected_shape:
            raise ValueError("Bridge trace schema differs from its metadata")
        array_metadata[condition] = {"path": str(path), "shape": list(values.shape),
                                     "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    settings = {"bootstrap_samples": config["bootstrap_samples"], "bootstrap_seed": config["bootstrap_seed"]}
    manifest = {"bridge_identity": resolved["identity"], "cache_identity": metadata["identity"],
                "probe_analysis_identity": analysis["cache_analysis_identity"], "arrays": array_metadata,
                "layers": layers, "positions": list(POSITIONS), "conditions": conditions, "settings": settings,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "selected_method": "scaled_l1_tuned", "selection": "frozen; no new hyperparameter selection"}
    identity = digest(manifest)
    manifest["identity"] = identity
    output = args.output_dir.resolve()
    if (output / "analysis_config.json").exists():
        if json.loads((output / "analysis_config.json").read_text())["identity"] != identity:
            raise ValueError("Existing readout analysis belongs to a different bridge or settings")
    save_json(output / "analysis_config.json", manifest)
    jobs = [{"seed": int(seed), "layer": layer, "position": position}
            for seed in sorted(splits, key=int) for layer in layers for position in POSITIONS]
    init_args = (str(cache), str(bridge_cache), str(probe_dir), str(output), identity, layers, conditions, settings)
    if args.workers < 1:
        raise ValueError("workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=init_args) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            print(json.dumps({"completed": index, "total": len(jobs), **future.result()}), flush=True)
    aggregate(output, identity, jobs, conditions, settings)
    print("BRIDGE READOUT COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
