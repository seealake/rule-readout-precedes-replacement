from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.analyze_rebuttal_bridge_readout import (
    log_probabilities,
    refit_selected_probe,
    require_complete_bridge,
    summarize_rows,
    METRICS,
)
from scripts.analyze_rebuttal_probes import fit_probe, prepare_features


def test_refit_reproduces_saved_predictions_and_frozen_settings():
    rng = np.random.default_rng(8)
    values = rng.normal(size=(36, 4)).astype(np.float32)
    labels = np.array(["a", "b", "c"] * 12)
    values[:, :3] += np.eye(3, dtype=np.float32)[np.tile(np.arange(3), 12)] * 3
    prompts = [{"rule2_id": label} for label in labels]
    split = {"train_indices": list(range(24)), "val_indices": list(range(24, 30)), "test_indices": list(range(30, 36))}
    indices = {name: split[name + "_indices"] for name in ("train", "val", "test")}
    arrays, _ = prepare_features(values, indices, standardize=True)
    truth = {name: labels[rows] for name, rows in indices.items()}
    saved = fit_probe(arrays, truth, penalty="l1", c_value=1.0, max_iter=1000, tolerance=1e-3, random_seed=0)
    saved["standardized"] = True
    model, scaler, encoder, metadata = refit_selected_probe(values, prompts, split, saved)
    assert metadata["test_predictions_reproduced"] is True
    assert model.C == 1.0
    assert metadata["scaler_fit_samples"] == 24
    logs = log_probabilities(model, scaler, values)
    np.testing.assert_allclose(np.exp(logs).sum(axis=1), 1.0)
    assert encoder.classes_.tolist() == ["a", "b", "c"]
    saved["predictions"]["test"][0] = "wrong"
    with pytest.raises(AssertionError, match="recorded test predictions"):
        refit_selected_probe(values, prompts, split, saved)


def test_readout_refuses_incomplete_or_mismatched_bridge(tmp_path):
    (tmp_path / "resolved_config.json").write_text(json.dumps({"identity": "a"}))
    (tmp_path / "summary.json").write_text(json.dumps({"identity": "a", "complete": False}))
    with pytest.raises(ValueError, match="complete matching"):
        require_complete_bridge(tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps({"identity": "b", "complete": True}))
    with pytest.raises(ValueError, match="complete matching"):
        require_complete_bridge(tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps({"identity": "a", "complete": True}))
    assert require_complete_bridge(tmp_path)["identity"] == "a"


def test_stable_log_probabilities_do_not_underflow():
    class Scaler:
        def transform(self, values):
            return values

    class Classifier:
        def decision_function(self, values):
            return np.array([[10000, -10000, 0]] * len(values))

    values = log_probabilities(Classifier(), Scaler(), np.zeros((2, 3)))
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[0], [0, -20000, -10000])


def test_summary_keeps_same_and_different_answer_samples_separate():
    rows = []
    for index in range(4):
        rows.append({"group_key": ["r", "pre", str(index // 2)],
                     "gold_base": "X", "gold_cf": "X" if index < 2 else "Y",
                     **{metric: float(index) for metric in METRICS}})
    result = summarize_rows(rows, {"bootstrap_samples": 50, "bootstrap_seed": 4})
    assert result["all"]["n"] == 4
    assert result["same_answer"]["n"] == result["different_answer"]["n"] == 2
    assert result["same_answer"]["metrics"]["induced_cf_evidence"]["mean"] == .5
    assert result["different_answer"]["metrics"]["induced_cf_evidence"]["mean"] == 2.5
