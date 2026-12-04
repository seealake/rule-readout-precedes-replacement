from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.summarize_layer_scans import (
    PROBE_METHODS,
    cluster_ratio,
    conditional_observations,
    curve_summary,
    render_text,
    summarize_conditional,
    summarize_geometry,
    summarize_model,
    summarize_observations,
)


def test_clusters_remain_shared_across_repeated_seed_observations():
    groups = [("a",), ("b",), ("a",), ("b",)]
    result = cluster_ratio([1, 0, 1, 0], [1, 1, 1, 1], groups, draws=1000, seed=7)
    assert result["n_observations"] == 4
    assert result["n_groups"] == 2
    assert result["numerator"] == 2
    assert result["value"] == 0.5
    assert result["bootstrap95"] == [0.0, 1.0]


def test_conditional_denominator_keeps_zero_eligible_groups():
    result = cluster_ratio([1, 0, 1, 0], [1, 0, 1, 0], [("a",), ("b",), ("a",), ("b",)], draws=1000, seed=4)
    assert result["n_groups"] == 2
    assert result["denominator"] == 2
    assert result["value"] == 1.0
    assert 0 < result["valid_bootstrap_draws"] < 1000
    empty = cluster_ratio([0, 0], [0, 0], [("a",), ("b",)], draws=100, seed=1)
    assert empty["value"] is None
    assert empty["bootstrap95"] is None


def test_zero_replacement_curve_has_no_spurious_early_onset():
    result = curve_summary({0: 0.0, 10: 0.0, 20: 0.0}, kind="replacement")
    assert result["original_criterion_onset"] is None
    assert result["primary"]["status"] == "no_effect_above_minimum_peak"
    assert all(value is None for value in result["primary"]["onsets"].values())


def test_flat_high_readout_is_early_under_chance_normalization():
    result = curve_summary({0: 1.0, 10: 1.0, 20: 1.0}, kind="probe", chance=1 / 6)
    assert result["original_criterion_onset"] == 0
    assert result["primary"]["onsets"]["0.5"] == 0
    assert result["observed_L0_sensitivity"]["onsets"]["0.5"] is None
    assert result["observed_L0_sensitivity"]["status"] == "no_positive_range_above_baseline"


def test_same_answer_and_already_cf_cases_have_distinct_counts():
    rows = [
        dict(base_index=0, cf_index=1, group_key=["a"], gold_base="X", gold_cf="Y",
             parsed_base="X", parsed_cf="Y", parsed="Y", flip_to_cf=True, margin=1.0, margin_change=2.0),
        dict(base_index=2, cf_index=3, group_key=["b"], gold_base="X", gold_cf="X",
             parsed_base="X", parsed_cf="X", parsed="X", flip_to_cf=False, margin=0.0, margin_change=0.0),
        dict(base_index=4, cf_index=5, group_key=["c"], gold_base="X", gold_cf="Y",
             parsed_base="Y", parsed_cf="Y", parsed="Y", flip_to_cf=False, margin=1.0, margin_change=0.0),
    ]
    metrics = summarize_observations(rows, draws=200, seed=42)["metrics"]
    assert metrics["flip_rate"]["value"] == 1 / 3
    assert metrics["different_target_flip_rate"]["value"] == 1 / 2
    assert metrics["both_correct_different_target_flip_rate"]["value"] == 1
    assert metrics["patched_cf_hit_rate"]["value"] == 1
    assert metrics["base_cf_hit_rate"]["value"] == 2 / 3
    wrong = copy.deepcopy(rows)
    wrong[2]["flip_to_cf"] = True
    with pytest.raises(ValueError, match="flip flags"):
        summarize_observations(wrong, draws=100, seed=0)


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _build_tiny_run(tmp_path: Path) -> Path:
    root, cache = tmp_path / "tiny", tmp_path / "cache"
    inventory = [{"prompt": f"prompt{i}", "gold_answer": "X" if i % 2 == 0 else "Y",
                  "rule2_id": "rule_a" if i % 2 == 0 else "rule_b", "group_key": [f"group{i//2}"]}
                 for i in range(6)]
    baselines = {str(i): {"parsed": sample["gold_answer"]} for i, sample in enumerate(inventory)}
    seeds = [42, 123, 777]
    splits = {}
    for group, seed in enumerate(seeds):
        test = [2 * group, 2 * group + 1]
        train = [2 * ((group + 1) % 3), 2 * ((group + 1) % 3) + 1]
        val = [2 * ((group + 2) % 3), 2 * ((group + 2) % 3) + 1]
        splits[str(seed)] = {"train_indices": train, "val_indices": val, "test_indices": test,
                             "test_pairs": [{"base_index": i, "cf_index": i ^ 1} for i in test]}
    spec = dict(patch_layers=[0, 1], patch_positions=["answer_window"], marker_check_layers=[],
                probe_layers=[0, 1], validation_layer=1)
    _write(root / "resolved_config.json", {"identity": "model-id", "model": "tiny", "cache": str(cache),
                                           "config": {"seeds": seeds, "models": {"tiny": spec}}})
    _write(cache / "metadata.json", {"identity": "model-id", "complete": True, "repo": "local/tiny",
                                     "revision": "fixed", "dtype": "bfloat16", "quantized": False,
                                     "attention": "sdpa"})
    _write(cache / "prompts.json", inventory)
    _write(cache / "splits.json", splits)
    _write(cache / "baselines.json", baselines)
    (cache / "activations.npy").write_bytes(b"fixture: arrays are not loaded by the summarizer")
    for layer in (0, 1):
        records = {}
        for i, sample in enumerate(inventory):
            donor = inventory[i ^ 1]
            records[f"{i}:{i^1}"] = dict(base_index=i, cf_index=i ^ 1, group_key=sample["group_key"],
                gold_base=sample["gold_answer"], gold_cf=donor["gold_answer"], parsed_base=sample["gold_answer"],
                parsed_cf=donor["gold_answer"], parsed=donor["gold_answer"] if layer else sample["gold_answer"],
                flip_to_cf=bool(layer), margin=1 if layer else -1, margin_change=2 if layer else 0)
        _write(root / "patches" / f"L{layer}_answer_window.json", dict(identity="model-id", complete=True,
            layer=layer, position="answer_window", records=records,
            per_seed={str(seed): {"flip_count": 2 if layer else 0} for seed in seeds}))
    probe_root = root / "probe_analysis"
    stat = (cache / "activations.npy").stat()
    _write(probe_root / "analysis_config.json", dict(cache_analysis_identity="probe-id", cache_dir=str(cache),
        settings={"readable_margin": 0.15}, activations={"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        file_sha256={name: hashlib.sha256((cache / name).read_bytes()).hexdigest()
                     for name in ("metadata.json", "prompts.json", "splits.json")}))
    _write(probe_root / "summary.json", {"cache_analysis_identity": "probe-id", "conditional": []})
    for seed in seeds:
        split = splits[str(seed)]
        indices = {name: split[f"{name}_indices"] for name in ("train", "val", "test")}
        truth = {name: [inventory[i]["rule2_id"] for i in rows] for name, rows in indices.items()}
        for layer in (0, 1):
            accuracy = 1.0 if layer else 0.5
            methods = {method: dict(accuracy={name: accuracy for name in indices}, chance=0.5,
                predictions={"test": truth["test"] if layer else ["rule_a", "rule_a"]},
                settings={"C": 0.1}, converged=True, n_iter=[1], nonzero_coefficients=2,
                test_group_bootstrap95={"mean": accuracy}, paired_difference_from_raw_l1={})
                for method in PROBE_METHODS}
            _write(probe_root / f"probes/seed_{seed}/layer_{layer}/marker.json", dict(
                cache_analysis_identity="probe-id", task=dict(seed=seed, layer=layer, position="marker", kind="probes"),
                result=dict(indices=indices, truth=truth, methods=methods)))
    return root


def test_joint_report_uses_matching_identities_and_all_methods(tmp_path):
    root = _build_tiny_run(tmp_path)
    result = summarize_model(root, draws=100, bootstrap_seed=42, patch_only=False, probe_subdir="probe_analysis")
    assert len(result["joint_onsets"]) == 3 * len(PROBE_METHODS)
    for row in result["joint_onsets"]:
        assert row["primary"]["0.5"]["readout"] == 1
        assert row["primary"]["0.5"]["replacement"] == 1
    assert result["baseline"]["pooled"]["n_observations"] == 6
    text = render_text({"models": {"tiny": result}})
    assert "New grouped-split" in text
    assert "6/6" in text
    assert "theoretical" not in text or "chance" in text
    path = root / "patches/L0_answer_window.json"
    payload = json.loads(path.read_text())
    payload["identity"] = "different-cache"
    _write(path, payload)
    with pytest.raises(ValueError, match="identity mismatch"):
        summarize_model(root, draws=100, bootstrap_seed=42, patch_only=True, probe_subdir="probe_analysis")


def test_incomplete_probe_results_fail_instead_of_cherry_picking(tmp_path):
    root = _build_tiny_run(tmp_path)
    (root / "probe_analysis/probes/seed_777/layer_1/marker.json").unlink()
    with pytest.raises(ValueError, match="Incomplete probe grid"):
        summarize_model(root, draws=100, bootstrap_seed=42, patch_only=False, probe_subdir="probe_analysis")


def test_full_residual_and_projected_conditional_predictions_stay_distinct():
    prompts = [{"group_key": ["g"], "post_query_input": "A", "gold_answer": "X", "rule2_id": label}
               for label in ("rule_a", "rule_b")]
    split = {"test_indices": [0, 1]}
    full = {"strata": [{"status": "complete", "query": "A", "answer": "X", "chance": 0.5,
                        "indices": {"test": [0, 1]},
                        "rule_probe": {"predictions": {"test": ["rule_a", "rule_b"]}},
                        "shuffled_probe": {"predictions": {"test": ["rule_a", "rule_a"]}}}],
            "aggregate": {"n_test_scored": 2}}
    projected = copy.deepcopy(full)
    projected["strata"][0]["rule_probe"]["predictions"]["test"] = ["rule_a", "rule_a"]
    full_rows = conditional_observations(full, prompts, split, 42)
    plane_rows = conditional_observations(projected, prompts, split, 42)
    full_summary = summarize_conditional(full_rows, draws=100, seed=42)
    plane_summary = summarize_conditional(plane_rows, draws=100, seed=42)
    assert full_summary["rule"]["value"] == 1.0
    assert plane_summary["rule"]["value"] == plane_summary["chance"] == 0.5
    duplicated = summarize_conditional(full_rows + full_rows, draws=100, seed=42)
    assert duplicated["n_observations"] == 4
    assert duplicated["n_unique_groups"] == 1


def test_geometry_cache_identity_must_match_replacement(tmp_path):
    _write(tmp_path / "geometry_config.json", {"cache_identity": "different-cache"})
    with pytest.raises(ValueError, match="different caches"):
        summarize_geometry(tmp_path, "matching-cache", [], {}, {}, draws=100, seed=42)
