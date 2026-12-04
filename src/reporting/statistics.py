"""Shared statistical helpers for experiment reporting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm


WILSON_ALPHA = 0.05


def wilson_score_interval(successes: int, total: int, alpha: float = WILSON_ALPHA) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid Wilson count: successes={successes}, total={total}")

    z = float(norm.ppf(1 - alpha / 2))
    phat = successes / total
    denom = 1 + z ** 2 / total
    center = (phat + z ** 2 / (2 * total)) / denom
    spread = z * np.sqrt((phat * (1 - phat) + z ** 2 / (4 * total)) / total) / denom
    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)
    return float(lower), float(upper)


def mcnemar_exact(binary_a: np.ndarray | list[bool], binary_b: np.ndarray | list[bool]) -> dict[str, Any]:
    a = np.asarray(binary_a, dtype=bool)
    b = np.asarray(binary_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("McNemar inputs must have the same shape")
    if a.size == 0:
        return {
            "n": 0,
            "concordant_zero": 0,
            "concordant_one": 0,
            "b_only": 0,
            "a_only": 0,
            "discordant": 0,
            "delta_rate": 0.0,
            "p_value": 1.0,
        }
    b_only = int(np.sum((~a) & b))
    a_only = int(np.sum(a & (~b)))
    concordant_zero = int(np.sum((~a) & (~b)))
    concordant_one = int(np.sum(a & b))
    discordant = b_only + a_only
    p_value = 1.0 if discordant == 0 else float(binomtest(min(b_only, a_only), n=discordant, p=0.5).pvalue)
    return {
        "n": int(a.shape[0]),
        "concordant_zero": concordant_zero,
        "concordant_one": concordant_one,
        "b_only": b_only,
        "a_only": a_only,
        "discordant": discordant,
        "delta_rate": float(np.mean(b.astype(np.int32) - a.astype(np.int32))),
        "p_value": p_value,
    }


def bootstrap_confidence_interval(
    values: np.ndarray | list[float],
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": 0.0,
            "low": 0.0,
            "high": 0.0,
            "alpha": alpha,
            "n_boot": n_boot,
            "n": 0,
        }

    stat_fn = statistic or (lambda sample: float(np.mean(sample)))
    rng = np.random.default_rng(seed)
    bootstrap_values = []
    for _ in range(n_boot):
        sample = array[rng.integers(0, array.size, size=array.size)]
        bootstrap_values.append(float(stat_fn(sample)))

    low, high = np.quantile(bootstrap_values, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": float(stat_fn(array)),
        "low": float(low),
        "high": float(high),
        "alpha": alpha,
        "n_boot": n_boot,
        "n": int(array.size),
    }


def paired_bootstrap_mean_difference(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    array_a = np.asarray(values_a, dtype=np.float64)
    array_b = np.asarray(values_b, dtype=np.float64)
    if array_a.shape != array_b.shape:
        raise ValueError("Paired bootstrap inputs must have the same shape")
    if array_a.size == 0:
        return {
            "mean_diff": 0.0,
            "low": 0.0,
            "high": 0.0,
            "alpha": alpha,
            "n_boot": n_boot,
            "n": 0,
        }

    diffs = array_b - array_a
    summary = bootstrap_confidence_interval(diffs, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "mean_diff": summary["mean"],
        "low": summary["low"],
        "high": summary["high"],
        "alpha": alpha,
        "n_boot": n_boot,
        "n": summary["n"],
    }


def paired_tost(
    binary_a: np.ndarray | list[bool],
    binary_b: np.ndarray | list[bool],
    *,
    margin: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    array_a = np.asarray(binary_a, dtype=np.float64)
    array_b = np.asarray(binary_b, dtype=np.float64)
    if array_a.shape != array_b.shape:
        raise ValueError("TOST inputs must have the same shape")
    if margin <= 0:
        raise ValueError("TOST margin must be positive")
    if array_a.size == 0:
        raise ValueError("TOST requires at least one paired observation")

    diff = array_a - array_b
    n = diff.shape[0]
    mean_diff = float(np.mean(diff))
    sample_var = float(np.var(diff, ddof=1)) if n > 1 else 0.0
    se = float(np.sqrt(sample_var / n)) if sample_var > 0 else 0.0

    if se == 0.0:
        lower_p = 0.0 if mean_diff > -margin else 1.0
        upper_p = 0.0 if mean_diff < margin else 1.0
        z_lower = float("inf") if lower_p == 0.0 else float("-inf")
        z_upper = float("-inf") if upper_p == 0.0 else float("inf")
        ci_low = mean_diff
        ci_high = mean_diff
    else:
        z_lower = (mean_diff + margin) / se
        z_upper = (mean_diff - margin) / se
        lower_p = float(1 - norm.cdf(z_lower))
        upper_p = float(norm.cdf(z_upper))
        z_ci = float(norm.ppf(1 - alpha))
        ci_low = mean_diff - z_ci * se
        ci_high = mean_diff + z_ci * se

    return {
        "n": int(n),
        "margin": float(margin),
        "mean_diff": mean_diff,
        "se": se,
        "z_lower": z_lower,
        "z_upper": z_upper,
        "p_lower": lower_p,
        "p_upper": upper_p,
        "ci90_low": ci_low,
        "ci90_high": ci_high,
        "equivalent": bool(lower_p < alpha and upper_p < alpha),
    }


def _normalize_categorical(
    values: np.ndarray | list[float],
    *,
    epsilon: float,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        raise ValueError("Categorical distribution must have at least one dimension")
    if array.shape[-1] <= 0:
        raise ValueError("Categorical distribution must have a non-empty last dimension")

    clipped = np.clip(array, epsilon, None)
    normalizer = clipped.sum(axis=-1, keepdims=True)
    if np.any(normalizer <= 0):
        raise ValueError("Categorical distribution must have positive total mass")
    return clipped / normalizer


def kl_divergence_categorical(
    p: np.ndarray | list[float],
    q: np.ndarray | list[float],
    *,
    epsilon: float = 1e-12,
) -> float | np.ndarray:
    """Compute KL(p || q) on the last axis after safe normalization."""

    p_array = _normalize_categorical(p, epsilon=epsilon)
    q_array = _normalize_categorical(q, epsilon=epsilon)
    if p_array.shape != q_array.shape:
        raise ValueError("KL inputs must have the same shape")

    values = np.sum(p_array * (np.log(p_array) - np.log(q_array)), axis=-1)
    if np.ndim(values) == 0:
        return float(values)
    return values


def jensen_shannon_divergence(
    p: np.ndarray | list[float],
    q: np.ndarray | list[float],
    *,
    epsilon: float = 1e-12,
) -> float | np.ndarray:
    """Compute the Jensen-Shannon divergence on the last axis."""

    p_array = _normalize_categorical(p, epsilon=epsilon)
    q_array = _normalize_categorical(q, epsilon=epsilon)
    if p_array.shape != q_array.shape:
        raise ValueError("JS inputs must have the same shape")

    midpoint = 0.5 * (p_array + q_array)
    values = 0.5 * (
        np.asarray(kl_divergence_categorical(p_array, midpoint, epsilon=epsilon))
        + np.asarray(kl_divergence_categorical(q_array, midpoint, epsilon=epsilon))
    )
    if np.ndim(values) == 0:
        return float(values)
    return values


def _mean_difference_p_value(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    *,
    paired: bool,
) -> float:
    if paired:
        if sample_a.shape != sample_b.shape:
            raise ValueError("Paired power analysis requires equal-shape samples")
        diff = sample_b - sample_a
        if diff.size == 0:
            return 1.0
        mean_diff = float(np.mean(diff))
        std_diff = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
        se = std_diff / np.sqrt(diff.size) if std_diff > 0 else 0.0
    else:
        mean_diff = float(np.mean(sample_b) - np.mean(sample_a))
        var_a = float(np.var(sample_a, ddof=1)) if sample_a.size > 1 else 0.0
        var_b = float(np.var(sample_b, ddof=1)) if sample_b.size > 1 else 0.0
        se = float(np.sqrt(var_a / max(sample_a.size, 1) + var_b / max(sample_b.size, 1)))

    if se == 0.0:
        return 0.0 if mean_diff != 0.0 else 1.0
    z_value = abs(mean_diff / se)
    return float(2 * (1 - norm.cdf(z_value)))


def bootstrap_power_analysis(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
    *,
    sample_size: int | list[int],
    paired: bool = True,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate bootstrap power for detecting the observed mean difference.

    The function resamples from the empirical arrays, applies a two-sided
    normal-approximation test on the resampled mean difference, and reports the
    fraction of bootstrap replicates that would reject the null.
    """

    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    array_a = np.asarray(values_a, dtype=np.float64)
    array_b = np.asarray(values_b, dtype=np.float64)
    if array_a.ndim != 1 or array_b.ndim != 1:
        raise ValueError("bootstrap_power_analysis expects 1D inputs")
    if paired and array_a.shape != array_b.shape:
        raise ValueError("Paired power analysis requires equal-shape inputs")
    if array_a.size == 0 or array_b.size == 0:
        raise ValueError("bootstrap_power_analysis requires non-empty inputs")

    requested_sizes = [sample_size] if isinstance(sample_size, int) else list(sample_size)
    if not requested_sizes:
        raise ValueError("sample_size must contain at least one positive integer")

    rng = np.random.default_rng(seed)
    observed_mean_diff = float(np.mean(array_b - array_a)) if paired else float(np.mean(array_b) - np.mean(array_a))
    per_sample_size = {}

    for n in requested_sizes:
        if n <= 0:
            raise ValueError("sample_size values must be positive")
        rejects = 0
        for _ in range(n_boot):
            if paired:
                indices = rng.integers(0, array_a.size, size=n)
                sample_a = array_a[indices]
                sample_b = array_b[indices]
            else:
                sample_a = array_a[rng.integers(0, array_a.size, size=n)]
                sample_b = array_b[rng.integers(0, array_b.size, size=n)]
            p_value = _mean_difference_p_value(sample_a, sample_b, paired=paired)
            rejects += int(p_value < alpha)

        per_sample_size[str(int(n))] = {
            "sample_size": int(n),
            "power": float(rejects / n_boot),
            "alpha": float(alpha),
            "n_boot": int(n_boot),
        }

    result = {
        "paired": bool(paired),
        "observed_mean_diff": observed_mean_diff,
        "alpha": float(alpha),
        "n_boot": int(n_boot),
        "per_sample_size": per_sample_size,
    }
    if len(requested_sizes) == 1:
        result.update(per_sample_size[str(int(requested_sizes[0]))])
    return result
