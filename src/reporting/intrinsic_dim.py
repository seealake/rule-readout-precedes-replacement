"""Two-nearest-neighbor (TwoNN) intrinsic dimension estimation and bootstrap helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors


def estimate_twonn_intrinsic_dim(points: np.ndarray) -> dict[str, Any]:
    """Estimate intrinsic dimension using the TwoNN ratio estimator."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 3:
        return {
            "estimate": 0.0,
            "n_points": int(array.shape[0]) if array.ndim == 2 else 0,
            "n_valid": 0,
            "mean_log_mu": 0.0,
            "median_mu": 0.0,
        }

    nn = NearestNeighbors(n_neighbors=3, metric="euclidean")
    nn.fit(array)
    distances, _ = nn.kneighbors(array)
    d1 = distances[:, 1]
    d2 = distances[:, 2]
    valid = np.isfinite(d1) & np.isfinite(d2) & (d1 > 1e-12) & (d2 > d1)
    if not np.any(valid):
        return {
            "estimate": 0.0,
            "n_points": int(array.shape[0]),
            "n_valid": 0,
            "mean_log_mu": 0.0,
            "median_mu": 0.0,
        }

    mu = d2[valid] / d1[valid]
    log_mu = np.log(mu)
    estimate = float(1.0 / max(np.mean(log_mu), 1e-12))
    return {
        "estimate": estimate,
        "n_points": int(array.shape[0]),
        "n_valid": int(valid.sum()),
        "mean_log_mu": float(np.mean(log_mu)),
        "median_mu": float(np.median(mu)),
    }


def bootstrap_twonn_intrinsic_dim(points: np.ndarray, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Compute bootstrap confidence bounds for the TwoNN intrinsic dimension estimate."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 3:
        return {"low": 0.0, "high": 0.0, "mean": 0.0, "n_boot": n_boot, "n_valid_boot": 0}

    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        sample_indices = rng.integers(0, array.shape[0], size=array.shape[0])
        estimate = estimate_twonn_intrinsic_dim(array[sample_indices])["estimate"]
        if np.isfinite(estimate) and estimate > 0:
            estimates.append(float(estimate))

    if not estimates:
        return {"low": 0.0, "high": 0.0, "mean": 0.0, "n_boot": n_boot, "n_valid_boot": 0}

    arr = np.asarray(estimates, dtype=np.float64)
    return {
        "low": float(np.percentile(arr, 2.5)),
        "high": float(np.percentile(arr, 97.5)),
        "mean": float(np.mean(arr)),
        "n_boot": n_boot,
        "n_valid_boot": len(estimates),
    }


_estimate_twonn_intrinsic_dim = estimate_twonn_intrinsic_dim
_bootstrap_twonn_intrinsic_dim = bootstrap_twonn_intrinsic_dim
