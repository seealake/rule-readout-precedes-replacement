"""Standardization and ridge regression utilities for activation-delta prediction."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_standardization_stats(features: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-feature mean and standard deviation from training activations."""
    return {
        "mean": features.mean(axis=0).astype(np.float32),
        "std": features.std(axis=0).astype(np.float32),
    }


def standardize_features(
    features: np.ndarray,
    stats: dict[str, np.ndarray],
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply z-score standardization using precomputed training statistics."""
    return ((features - stats["mean"]) / (stats["std"] + eps)).astype(np.float32)


def fit_standardized_ridge(
    train_features: np.ndarray,
    train_z_targets: np.ndarray,
    val_features: np.ndarray,
    val_z_targets: np.ndarray,
    *,
    alpha: float = 100.0,
) -> tuple[Any, dict[str, float]]:
    """Fit a ridge regressor predicting pre-standardized subspace coordinates from base states."""
    from sklearn.linear_model import Ridge

    ridge = Ridge(alpha=alpha).fit(train_features, train_z_targets)
    z_pred_val = ridge.predict(val_features)
    val_mse = float(np.mean((z_pred_val - val_z_targets) ** 2))

    pred_2d = z_pred_val[:, None] if z_pred_val.ndim == 1 else z_pred_val
    targ_2d = val_z_targets[:, None] if val_z_targets.ndim == 1 else val_z_targets
    numer = np.sum(pred_2d * targ_2d, axis=1)
    denom = np.linalg.norm(pred_2d, axis=1) * np.linalg.norm(targ_2d, axis=1) + 1e-10
    val_cosine = float(np.mean(numer / denom))

    return ridge, {"val_mse": val_mse, "val_cosine": val_cosine}
