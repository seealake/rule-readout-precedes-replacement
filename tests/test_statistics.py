from __future__ import annotations

import numpy as np

from src.reporting.statistics import (
    bootstrap_power_analysis,
    jensen_shannon_divergence,
    kl_divergence_categorical,
)


def test_kl_divergence_is_zero_for_identical_distributions():
    assert kl_divergence_categorical([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0.0


def test_kl_divergence_normalizes_inputs():
    value = kl_divergence_categorical([2.0, 3.0, 5.0], [1.0, 1.0, 8.0])
    assert value > 0.0


def test_js_divergence_is_symmetric():
    forward = jensen_shannon_divergence([0.8, 0.2], [0.3, 0.7])
    backward = jensen_shannon_divergence([0.3, 0.7], [0.8, 0.2])
    assert abs(forward - backward) < 1e-12
    assert forward > 0.0


def test_divergence_helpers_support_batched_inputs():
    p = np.array([[0.7, 0.3], [0.1, 0.9]])
    q = np.array([[0.6, 0.4], [0.9, 0.1]])
    kl = kl_divergence_categorical(p, q)
    js = jensen_shannon_divergence(p, q)
    assert kl.shape == (2,)
    assert js.shape == (2,)


def test_bootstrap_power_analysis_reports_multiple_sample_sizes():
    a = np.zeros(200, dtype=np.float64)
    b = np.ones(200, dtype=np.float64)
    summary = bootstrap_power_analysis(a, b, sample_size=[30, 90], n_boot=200, seed=7)
    assert summary["paired"] is True
    assert summary["per_sample_size"]["30"]["power"] >= 0.9
    assert summary["per_sample_size"]["90"]["power"] >= summary["per_sample_size"]["30"]["power"]


def test_bootstrap_power_analysis_supports_independent_inputs():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=0.0, scale=1.0, size=400)
    b = rng.normal(loc=0.7, scale=1.0, size=400)
    summary = bootstrap_power_analysis(a, b, sample_size=90, paired=False, n_boot=200, seed=1)
    assert summary["sample_size"] == 90
    assert 0.0 <= summary["power"] <= 1.0
    assert summary["observed_mean_diff"] > 0.0
