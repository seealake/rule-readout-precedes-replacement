from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_matched_probes import (
    conditional_strata,
    fit_probe,
    group_bootstrap,
    prepare_features,
    run_conditional_probes,
    select_regularization,
    validate_splits,
)
from src.datasets.ruleswitch.grouped_protocol import build_canonical_inventory, build_grouped_split


def test_scaler_uses_training_partition_only():
    features = np.array([[0, 2], [2, 2], [100, 2], [200, 2]], dtype=np.float32)
    indices = {"train": [0, 1], "val": [2], "test": [3]}
    arrays, scaler = prepare_features(features, indices, standardize=True)
    np.testing.assert_allclose(scaler.mean_, [1, 2])
    np.testing.assert_allclose(arrays["val"], [[99, 0]])
    np.testing.assert_allclose(arrays["test"], [[199, 0]])
    assert scaler.n_samples_seen_ == 2


def test_regularization_selection_never_uses_test_accuracy():
    candidates = [
        {"settings": {"C": 0.01}, "accuracy": {"val": 0.6, "test": 1.0}},
        {"settings": {"C": 1.0}, "accuracy": {"val": 0.8, "test": 0.4}},
        {"settings": {"C": 0.1}, "accuracy": {"val": 0.8, "test": 0.2}},
    ]
    assert select_regularization(candidates) is candidates[2]


def test_convergence_warning_is_recorded():
    rng = np.random.default_rng(17)
    features = rng.normal(size=(100, 12)).astype(np.float32)
    truth = np.where(features[:, 0] + features[:, 1] > 0, "rule_a", "rule_b")
    indices = {"train": list(range(70)), "val": list(range(70, 80)), "test": list(range(80, 100))}
    arrays, _ = prepare_features(features, indices, standardize=True)
    labels = {name: truth[rows] for name, rows in indices.items()}
    fitted = fit_probe(arrays, labels, penalty="l1", c_value=100, max_iter=1, tolerance=1e-12, random_seed=0)
    assert fitted["converged"] is False
    assert any(row["category"] == "ConvergenceWarning" for row in fitted["warnings"])
    assert set(fitted["predictions"]["test"]) <= {"rule_a", "rule_b"}


@pytest.fixture(scope="module")
def inventory():
    return build_canonical_inventory()


def test_split_validation_rejects_shared_inputs_and_groups(inventory):
    split = build_grouped_split(inventory, split_seed=42, cf_seed=1042)
    validate_splits(inventory, {"42": split})
    overlapping = copy.deepcopy(split)
    overlapping["val_indices"][0] = split["train_indices"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(inventory, {"42": overlapping})
    forged = copy.deepcopy(inventory)
    forged[split["val_indices"][0]]["group_key"] = forged[split["train_indices"][0]]["group_key"]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(forged, {"42": split})


def test_conditional_support_excludes_singleton_rule_choices(inventory):
    strata, excluded = conditional_strata(inventory)
    assert len(strata) == 9
    assert len(excluded) == 54
    for indices in strata.values():
        assert len(indices) == 24
        assert len({inventory[index]["rule2_id"] for index in indices}) == 2
        assert all(inventory[i]["rule1"][inventory[i]["post_query_input"]] != inventory[i]["gold_answer"]
                   for i in indices)
    assert all(inventory[i]["rule1"][inventory[i]["post_query_input"]] == inventory[i]["gold_answer"]
               for i in excluded)


def test_conditional_probe_uses_true_rule_labels_with_half_chance(inventory):
    labels = sorted({sample["rule2_id"] for sample in inventory})
    features = np.eye(len(labels), dtype=np.float32)[[labels.index(sample["rule2_id"]) for sample in inventory]]
    split = build_grouped_split(inventory, split_seed=42, cf_seed=1042)
    settings = dict(conditional_c=1.0, max_iter=100, tolerance=1e-5, probe_seed=0,
                    shuffle_seed=2718, bootstrap_seed=31415, bootstrap_samples=100)
    result = run_conditional_probes(features, inventory, split, settings)
    assert result["aggregate"]["n_test_scored"] == 72
    assert result["aggregate"]["excluded_singleton_counts"] == {"train": 30, "val": 6, "test": 18}
    assert result["aggregate"]["rule"]["mean"] == 1.0
    for row in result["strata"]:
        assert row["status"] == "complete"
        assert row["chance"] == 0.5
        assert row["rule_probe"]["class_labels"] == row["compatible_rule_labels"]
        assert row["rule_probe"]["label_counts"]["train"] == row["shuffled_probe"]["label_counts"]["train"]


def test_bootstrap_resamples_complete_groups():
    result = group_bootstrap(np.array([1, 1, 0, 0]), [("a",), ("a",), ("b",), ("b",)], draws=200, seed=4)
    assert result["n_groups"] == 2
    assert result["mean"] == 0.5
    assert result["low"] == 0.0
    assert result["high"] == 1.0


def test_cli_resumes_matching_outputs_and_rejects_changed_settings(tmp_path, inventory):
    cache, output = tmp_path / "cache", tmp_path / "analysis"
    cache.mkdir()
    labels = sorted({sample["rule2_id"] for sample in inventory})
    values = np.eye(len(labels), dtype=np.float32)[[labels.index(sample["rule2_id"]) for sample in inventory]]
    np.save(cache / "activations.npy", values[:, None, None, :])
    (cache / "metadata.json").write_text(json.dumps({"complete": True, "layers": [0], "positions": ["marker"]}))
    (cache / "prompts.json").write_text(json.dumps(inventory))
    (cache / "splits.json").write_text(json.dumps({"42": build_grouped_split(inventory, split_seed=42, cf_seed=1042)}))
    command = [sys.executable, "scripts/analyze_matched_probes.py", "--cache-dir", str(cache),
               "--output-dir", str(output), "--workers", "2", "--layers", "0", "--positions", "marker",
               "--conditional-layers", "0", "--c-grid", "0.1", "--max-iter", "150", "--bootstrap-samples", "100"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(command, cwd=root, env=env, check=True, capture_output=True, text=True)
    result_path = output / "probes/seed_42/layer_0/marker.json"
    first_mtime = result_path.stat().st_mtime_ns
    result = json.loads(result_path.read_text())
    assert result["result"]["scaling"]["samples_seen"] == 150
    assert result["result"]["methods"]["scaled_l2_tuned"]["accuracy"]["test"] == 1.0
    repeat = subprocess.run(command, cwd=root, env=env, check=True, capture_output=True, text=True)
    assert result_path.stat().st_mtime_ns == first_mtime
    assert repeat.stdout.count('"resumed": true') == 2
    changed = subprocess.run(command + ["--fixed-c", "0.2"], cwd=root, env=env,
                             capture_output=True, text=True)
    assert changed.returncode != 0
    assert "different cache or analysis settings" in changed.stderr
