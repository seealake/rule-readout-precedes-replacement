from __future__ import annotations

import copy
import json
import numpy as np
import pytest

from scripts.analyze_unscaled_probe_baselines import (
    SOLVER_PROFILES,
    build_sources,
    describe_split,
    make_jobs,
    map_exact_records,
    reconstruct_s3_style,
)
from scripts.analyze_matched_probes import fit_probe, prepare_features
from src.datasets.ruleswitch.grouped_protocol import build_canonical_inventory


@pytest.fixture(scope="module")
def inventory():
    return build_canonical_inventory()


def test_mapping_requires_exact_prompt_and_rule_identity(inventory):
    assert map_exact_records([inventory[3], inventory[3], inventory[8]], inventory) == [3, 3, 8]
    bad = copy.deepcopy(inventory[3])
    bad["prompt"] += " "
    with pytest.raises(ValueError, match="no exact cache match"):
        map_exact_records([bad], inventory)
    bad = copy.deepcopy(inventory[3])
    bad["rule2_id"] = "unrelated_rule"
    with pytest.raises(ValueError, match="rule label"):
        map_exact_records([bad], inventory)


def test_overlap_counts_preserve_repeated_test_rows(inventory):
    split = describe_split([inventory[0], inventory[0], inventory[1]],
                           [inventory[0], inventory[0], inventory[2]], inventory)
    assert split["unique_train_base_prompts"] == 2
    assert split["unique_test_base_prompts"] == 2
    assert split["overlap_unique_base_prompts"] == 1
    assert split["test_rows_seen_in_train"] == 2
    assert split["indices"]["train"] == [0, 0, 1]


def test_s3_reconstruction_uses_ten_repeated_rows(inventory):
    train, test, metadata = reconstruct_s3_style(42)
    assert (len(train), len(test)) == (1000, 90)
    expected = np.random.default_rng(42 + 991).integers(0, 990, size=10)
    assert train[990:] == [train[int(i)] for i in expected]
    assert metadata["train_repeated_samples"] == 10
    assert len(map_exact_records(train, inventory)) == 1000
    train[990]["rule2"]["A"] = "altered"
    assert train[int(expected[0])]["rule2"]["A"] != "altered"


def test_s3_style_and_s7_archive_provenance_remain_distinct(tmp_path, inventory):
    cache, archive = tmp_path / "cache", tmp_path / "archive"
    cache.mkdir()
    (cache / "prompts.json").write_text(json.dumps(inventory))
    train, test, _ = reconstruct_s3_style(42)
    folder = archive / "seed_42" / "datasets"
    folder.mkdir(parents=True)
    (folder / "train_pool.json").write_text(json.dumps(train))
    (folder / "test.json").write_text(json.dumps(test))
    _, sources, datasets = build_sources(cache, archive, [42])
    assert len(sources) == 2 and len(datasets) == 1
    assert sources["s3_style_reconstruction_seed_42"]["source_kind"] == "s3_style_reconstruction"
    assert sources["s7_archived_inputs_seed_42"]["source_kind"] == "s7_archived_inputs"
    assert len(make_jobs(datasets, [5, 23])) == 8
    assert "files" in sources["s7_archived_inputs_seed_42"]
    assert "files" not in sources["s3_style_reconstruction_seed_42"]


def test_scaler_preserves_training_multiplicity_and_excludes_test():
    features = np.array([[1.0], [3.0], [1000.0]], dtype=np.float32)
    indices = {"train": [0, 0, 1], "val": [], "test": [2]}
    arrays, scaler = prepare_features(features, indices, standardize=True)
    np.testing.assert_allclose(scaler.mean_, [5/3])
    assert scaler.n_samples_seen_ == 3
    assert arrays["val"].shape == (0, 1)


def test_solver_profiles_control_only_stopping_settings():
    arrays = {"train": np.array([[-2], [-1], [1], [2]], dtype=np.float32),
              "val": np.empty((0, 1), dtype=np.float32),
              "test": np.array([[-1.5], [1.5]], dtype=np.float32)}
    labels = {"train": np.array(["a", "a", "b", "b"]), "val": np.array([], dtype=str),
              "test": np.array(["a", "b"])}
    for profile in SOLVER_PROFILES.values():
        fit = fit_probe(arrays, labels, penalty="l1", c_value=.1, random_seed=0, **profile)
        assert fit["settings"]["C"] == .1
        assert fit["settings"]["random_state"] == 0
        assert fit["settings"]["max_iter"] == profile["max_iter"]
        assert fit["settings"]["tol"] == profile["tolerance"]
        assert fit["accuracy"]["val"] is None
