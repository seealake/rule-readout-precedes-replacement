"""Shared helpers for task and mechanism experiment runners."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from src.reporting.statistics import (
    bootstrap_confidence_interval,
    mcnemar_exact,
    paired_bootstrap_mean_difference,
    paired_tost,
    wilson_score_interval,
)


DEFAULT_SEEDS = [42, 123, 777]
DEFAULT_DIRECTION3_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_PROBE_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29, 33]
DEFAULT_PHASE_A_LAYERS = [0, 5, 9, 14, 17, 20, 22, 23, 24, 26, 29, 33]
DEFAULT_BOUNDARY_LAYERS = [0, 4, 8, 12, 16, 18, 20, 22, 23, 24, 26, 29, 33]
DEFAULT_RANK_GRID_16 = list(range(1, 17))
DEFAULT_TOST_MARGIN = 0.05


def parse_int_list(csv_text: str) -> list[int]:
    return [int(item.strip()) for item in csv_text.split(",") if item.strip()]


def parse_float_list(csv_text: str) -> list[float]:
    return [float(item.strip()) for item in csv_text.split(",") if item.strip()]


def parse_str_list(csv_text: str) -> list[str]:
    return [item.strip() for item in csv_text.split(",") if item.strip()]


def json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=json_default)


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def prepare_output_dir(*, output_root: str, output_dir: str | None) -> Path:
    if output_dir:
        path = Path(output_dir)
    else:
        path = Path(output_root) / time.strftime("%Y%m%d_%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_git_commit(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_root,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return result.stdout.strip()


def strip_sample_records(metric: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metric.items() if key != "sample_records"}


def load_canonical_seed_split(
    direction3_subdir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    seed_dir = direction3_subdir / f"seed_{seed}"
    train_data = load_json(seed_dir / "datasets" / "train_pool.json")
    test_data = load_json(seed_dir / "datasets" / "test.json")
    split_meta = load_json(seed_dir / "split_meta.json")
    seed_context = load_json(seed_dir / "seed_context_summary.json")
    seed_summary = load_json(seed_dir / "summary.json")
    return train_data, test_data, split_meta, seed_context, seed_summary


def metric_flip_count(metric: dict[str, Any]) -> int:
    sample_records = metric.get("sample_records")
    if sample_records is not None:
        return int(
            sum(
                1
                for record in sample_records
                if record.get("is_valid", False) and record.get("flip_to_cf", False)
            )
        )
    return int(round(float(metric.get("flip_to_cf_rate", 0.0)) * int(metric.get("n_total", 0))))


def add_wilson(metric: dict[str, Any]) -> dict[str, Any]:
    result = dict(metric)
    flip_count = metric_flip_count(metric)
    n_total = int(metric.get("n_total", 0))
    low, high = wilson_score_interval(flip_count, n_total)
    result["flip_count"] = flip_count
    result["wilson95_low"] = float(low)
    result["wilson95_high"] = float(high)
    return result


def valid_flip_array(records: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    valid_pairs = [
        (int(record["sample_index"]), bool(record["flip_to_cf"]))
        for record in records
        if record.get("is_valid", False)
    ]
    valid_pairs.sort(key=lambda pair: pair[0])
    indices = [pair[0] for pair in valid_pairs]
    values = np.asarray([pair[1] for pair in valid_pairs], dtype=bool)
    return values, indices


def align_flip_records(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    valid_a = {
        int(record["sample_index"]): bool(record["flip_to_cf"])
        for record in records_a
        if record.get("is_valid", False)
    }
    valid_b = {
        int(record["sample_index"]): bool(record["flip_to_cf"])
        for record in records_b
        if record.get("is_valid", False)
    }
    common = sorted(set(valid_a) & set(valid_b))
    if not common:
        raise ValueError("No aligned valid sample records found")
    arr_a = np.asarray([valid_a[index] for index in common], dtype=bool)
    arr_b = np.asarray([valid_b[index] for index in common], dtype=bool)
    return arr_a, arr_b, common


def aggregate_seed_metrics(
    seed_metrics: dict[int, dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not seed_metrics:
        return {}

    pooled = []
    per_seed_rows = []
    for split_seed, metric in sorted(seed_metrics.items()):
        values, _ = valid_flip_array(metric.get("sample_records", []))
        pooled.extend(values.astype(np.float64).tolist())
        per_seed_rows.append(
            {
                "seed": int(split_seed),
                "flip_to_cf_rate": float(metric["flip_to_cf_rate"]),
                "n_total": int(metric["n_total"]),
                "n_valid": int(metric["n_valid"]),
                "flip_count": int(np.sum(values.astype(np.int32))),
            }
        )

    pooled_array = np.asarray(pooled, dtype=np.float64)
    pooled_rate = float(np.mean(pooled_array)) if pooled_array.size else 0.0
    pooled_low, pooled_high = wilson_score_interval(int(np.sum(pooled_array)), int(pooled_array.size))
    seed_rates = np.asarray([row["flip_to_cf_rate"] for row in per_seed_rows], dtype=np.float64)

    return {
        "pooled_flip_rate": pooled_rate,
        "pooled_flip_count": int(np.sum(pooled_array)),
        "pooled_n": int(pooled_array.size),
        "pooled_wilson95_low": float(pooled_low),
        "pooled_wilson95_high": float(pooled_high),
        "seed_mean_flip_rate": float(np.mean(seed_rates)) if seed_rates.size else 0.0,
        "seed_bootstrap95": bootstrap_confidence_interval(seed_rates, n_boot=n_boot, seed=seed),
        "per_seed": per_seed_rows,
        "n_seeds": int(len(per_seed_rows)),
    }


def compare_seed_metrics(
    seed_metrics_a: dict[int, dict[str, Any]],
    seed_metrics_b: dict[int, dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
    tost_margin: float,
) -> dict[str, Any]:
    common_seeds = sorted(set(seed_metrics_a) & set(seed_metrics_b))
    if not common_seeds:
        raise ValueError("No common seeds available for paired comparison")

    pooled_a = []
    pooled_b = []
    per_seed_rows = []
    for split_seed in common_seeds:
        arr_a, arr_b, common = align_flip_records(
            seed_metrics_a[split_seed]["sample_records"],
            seed_metrics_b[split_seed]["sample_records"],
        )
        pooled_a.append(arr_a)
        pooled_b.append(arr_b)
        per_seed_rows.append(
            {
                "seed": int(split_seed),
                "mean_diff": float(np.mean(arr_b.astype(np.float64) - arr_a.astype(np.float64))),
                "n_common": int(len(common)),
            }
        )

    aligned_a = np.concatenate(pooled_a)
    aligned_b = np.concatenate(pooled_b)
    return {
        "n_common": int(aligned_a.size),
        "bootstrap": paired_bootstrap_mean_difference(aligned_a, aligned_b, n_boot=n_boot, seed=seed),
        "mcnemar": mcnemar_exact(aligned_a, aligned_b),
        "tost": paired_tost(aligned_a, aligned_b, margin=tost_margin),
        "per_seed": per_seed_rows,
    }


def compute_saturation_rank(
    rank_results: dict[int, dict[str, Any]],
    *,
    available_ranks: list[int],
    tost_margin: float,
) -> tuple[int | None, list[dict[str, Any]]]:
    adjacent_rows = []
    for lower_rank, higher_rank in zip(available_ranks[:-1], available_ranks[1:]):
        arr_lower, arr_higher, common = align_flip_records(
            rank_results[lower_rank]["sample_records"],
            rank_results[higher_rank]["sample_records"],
        )
        tost = paired_tost(arr_lower, arr_higher, margin=tost_margin)
        adjacent_rows.append(
            {
                "lower_rank": int(lower_rank),
                "higher_rank": int(higher_rank),
                "n_common": int(len(common)),
                "tost": tost,
            }
        )

    saturation_rank = None
    for index, candidate_rank in enumerate(available_ranks[:-1]):
        trailing = adjacent_rows[index:]
        if trailing and all(row["tost"]["equivalent"] for row in trailing):
            saturation_rank = int(candidate_rank)
            break
    return saturation_rank, adjacent_rows


def fit_probe_classifier(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Fit a standardized linear or MLP probe and return accuracy with Wilson 95% bounds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    if kind == "logistic_l1":
        clf = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=5000, random_state=0)),
        ])
    elif kind == "mlp_64":
        clf = Pipeline([
            ("scale", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64,),
                    max_iter=2000,
                    random_state=0,
                    early_stopping=True,
                    n_iter_no_change=20,
                ),
            ),
        ])
    else:
        raise ValueError(f"Unknown probe kind: {kind}")

    clf.fit(X_train, y_train_enc)
    train_acc = float(clf.score(X_train, y_train_enc))
    test_acc = float(clf.score(X_test, y_test_enc))
    n_correct = int(round(test_acc * len(y_test_enc)))
    wilson_low, wilson_high = wilson_score_interval(n_correct, len(y_test_enc))
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "chance": float(1.0 / len(encoder.classes_)),
        "n_classes": int(len(encoder.classes_)),
        "n_train": int(len(y_train_enc)),
        "n_test": int(len(y_test_enc)),
        "wilson95_low": float(wilson_low),
        "wilson95_high": float(wilson_high),
    }
