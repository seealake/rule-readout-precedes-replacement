"""Experiment B: On-manifold faithfulness check.

Assesses whether intervention-patched states remain close to the natural
activation manifold. Computes:
  1. Mahalanobis distance from patched states to natural cf-cloud
  2. kNN classifier accuracy (natural vs patched)
  3. PCA scatter visualization (base / cf / patched variants)

Addresses Makelov et al. 2024 and Grant et al. 2026 faithfulness concerns.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiment_runner_utils import load_canonical_seed_split
from src.datasets.ruleswitch.generator import (
    compute_token_positions,
    generate_disjoint_random_train_test,
)
from src.interventions.experiment_utils import (
    collect_paired_token_activations,
    collect_per_head_output_deltas,
)
from src.models.model_configs import load_model_from_config

DIRECTION3_4B = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
RESULTS_DIR = REPO_ROOT / "runs" / "on_manifold_check"


def _mahalanobis_distance(points: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Mean Mahalanobis distance from each point to cloud distribution."""
    mu = cloud.mean(axis=0)
    centered = cloud - mu
    cov = np.cov(centered, rowvar=False)
    cov += 1e-6 * np.eye(cov.shape[0])
    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)
    diff = points - mu
    dists = np.sqrt(np.sum(diff @ cov_inv * diff, axis=1))
    return dists


def _mahalanobis_in_pca(
    points: np.ndarray, cloud: np.ndarray, n_components: int = 50
) -> np.ndarray:
    """Mahalanobis in PCA-reduced space to avoid singularity."""
    pca = PCA(n_components=min(n_components, cloud.shape[0] - 1, cloud.shape[1]))
    cloud_pca = pca.fit_transform(cloud)
    points_pca = pca.transform(points)
    return _mahalanobis_distance(points_pca, cloud_pca)


def _knn_separability(natural: np.ndarray, patched: np.ndarray, k: int = 5) -> float:
    """Cross-validated kNN accuracy distinguishing natural from patched.
    Lower = more faithful (harder to distinguish)."""
    X = np.vstack([natural, patched])
    y = np.concatenate([np.zeros(len(natural)), np.ones(len(patched))])
    clf = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(clf, X, y, cv=min(5, len(y) // 2), scoring="accuracy")
    return float(scores.mean())


def _cosine_to_nearest(points: np.ndarray, cloud: np.ndarray) -> float:
    """Mean cosine similarity of each point to its nearest neighbor in cloud."""
    points_norm = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-10)
    cloud_norm = cloud / (np.linalg.norm(cloud, axis=1, keepdims=True) + 1e-10)
    sims = points_norm @ cloud_norm.T
    nearest_sims = sims.max(axis=1)
    return float(nearest_sims.mean())


def _plot_manifold(
    base_acts: np.ndarray,
    cf_acts: np.ndarray,
    patched_dict: dict[str, np.ndarray],
    title: str,
    out_path: Path,
):
    """PCA scatter plot of base, cf, and patched activations."""
    combined = np.vstack([base_acts, cf_acts])
    pca = PCA(n_components=2)
    pca.fit(combined)

    base_2d = pca.transform(base_acts)
    cf_2d = pca.transform(cf_acts)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(base_2d[:, 0], base_2d[:, 1], c="steelblue", alpha=0.4, s=20, label="Natural base")
    ax.scatter(cf_2d[:, 0], cf_2d[:, 1], c="firebrick", alpha=0.4, s=20, label="Natural CF")

    colors = ["green", "orange", "purple", "brown"]
    for i, (name, pts) in enumerate(patched_dict.items()):
        pts_2d = pca.transform(pts)
        ax.scatter(pts_2d[:, 0], pts_2d[:, 1], c=colors[i % len(colors)],
                   alpha=0.5, s=30, marker="x", label=name)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {out_path}")


def run_manifold_check_for_model(
    model_config: str,
    direction3_subdir: str | None,
    layer_idx: int,
    seeds: list[int],
    output_dir: Path,
) -> dict:
    """Run on-manifold check for one model at one layer."""
    model, tokenizer, _ = load_model_from_config(model_config)

    all_base = []
    all_cf = []
    all_wr_patched = []
    all_rank2_patched = []
    all_h3_patched = []

    try:
        for seed in seeds:
            print(f"  Seed {seed}: collecting activations at L{layer_idx}...")
            if direction3_subdir:
                d3 = Path(direction3_subdir)
                if not d3.is_absolute():
                    d3 = REPO_ROOT / d3
                if (d3 / f"seed_{seed}" / "datasets" / "test.json").exists():
                    _, test_data, *_ = load_canonical_seed_split(d3, seed)
                else:
                    _, test_data, _ = generate_disjoint_random_train_test(
                        task_version="v2.2", split_seed=seed,
                        train_total_samples=900, test_samples=90,
                    )
            else:
                _, test_data, _ = generate_disjoint_random_train_test(
                    task_version="v2.2", split_seed=seed,
                    train_total_samples=900, test_samples=90,
                )

            base_acts, cf_acts = collect_paired_token_activations(
                model, tokenizer, test_data,
                layer_idx=layer_idx,
                hook_point="resid_post",
                position_key="answer_start",
                token_position_fn=compute_token_positions,
            )
            deltas = cf_acts - base_acts

            wr_patched = base_acts + deltas  # = cf_acts (sanity check)

            pca = PCA(n_components=2)
            pca.fit(deltas)
            basis = pca.components_[:2]
            proj = deltas @ basis.T
            recon = proj @ basis
            rank2_patched = base_acts + recon

            all_base.append(base_acts)
            all_cf.append(cf_acts)
            all_wr_patched.append(wr_patched)
            all_rank2_patched.append(rank2_patched)

            # Per-head h3 patched (4B only, layer 23)
            if model_config == "gemma3_4b_it" and layer_idx == 23:
                print("    Collecting per-head deltas for h3...")
                head_deltas, _ = collect_per_head_output_deltas(
                    model, tokenizer, test_data,
                    layer_idx=layer_idx,
                )
                h3_patched_list = []
                for i in range(len(test_data)):
                    pos_info = compute_token_positions(test_data[i]["prompt"], tokenizer)
                    ans_pos = pos_info["answer_start"]
                    h3_delta = head_deltas[i][ans_pos, 3].numpy()
                    h3_patched_list.append(base_acts[i] + h3_delta)
                all_h3_patched.append(np.stack(h3_patched_list))

        base_all = np.vstack(all_base)
        cf_all = np.vstack(all_cf)
        wr_all = np.vstack(all_wr_patched)
        r2_all = np.vstack(all_rank2_patched)

        metrics = {}
        for name, patched in [("WR", wr_all), ("Rank-2", r2_all)]:
            maha = float(_mahalanobis_in_pca(patched, cf_all).mean())
            knn_acc = _knn_separability(cf_all, patched)
            cos_nn = _cosine_to_nearest(patched, cf_all)
            metrics[name] = {
                "mahalanobis_to_cf_mean": maha,
                "knn_accuracy": knn_acc,
                "cosine_to_nearest_cf": cos_nn,
            }
            print(f"  {name}: Maha={maha:.2f}, kNN_acc={knn_acc:.3f}, cos_NN={cos_nn:.4f}")

        patched_dict = {"WR-patched": wr_all, "Rank-2-patched": r2_all}

        if all_h3_patched:
            h3_all = np.vstack(all_h3_patched)
            maha = float(_mahalanobis_in_pca(h3_all, cf_all).mean())
            knn_acc = _knn_separability(cf_all, h3_all)
            cos_nn = _cosine_to_nearest(h3_all, cf_all)
            metrics["h3-only"] = {
                "mahalanobis_to_cf_mean": maha,
                "knn_accuracy": knn_acc,
                "cosine_to_nearest_cf": cos_nn,
            }
            print(f"  h3-only: Maha={maha:.2f}, kNN_acc={knn_acc:.3f}, cos_NN={cos_nn:.4f}")
            patched_dict["h3-only-patched"] = h3_all

        _plot_manifold(
            base_all, cf_all, patched_dict,
            f"{model_config} L{layer_idx} — Natural vs Patched",
            output_dir / f"manifold_scatter_{model_config}_L{layer_idx}.png",
        )

        maha_base = float(_mahalanobis_in_pca(base_all, cf_all).mean())
        metrics["base_to_cf_reference"] = {"mahalanobis_to_cf_mean": maha_base}
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direction3-subdir",
        default=DIRECTION3_4B,
        help="Direction 3 4B c3_1_rank_sweep directory (defaults to frozen archive).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to runs/on_manifold_check/<timestamp>).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else (RESULTS_DIR / timestamp)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 123, 777]
    results = {"timestamp": timestamp}

    # 4B L23
    print("=" * 60)
    print("4B L23 on-manifold check")
    print("=" * 60)
    results["4b_L23"] = run_manifold_check_for_model(
        "gemma3_4b_it", args.direction3_subdir, 23, seeds, output_dir,
    )

    # 12B L29 spot-check
    print("\n" + "=" * 60)
    print("12B L29 on-manifold check (spot-check)")
    print("=" * 60)
    results["12b_L29"] = run_manifold_check_for_model(
        "gemma3_12b_it", None, 29, seeds, output_dir,
    )

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll results saved to {output_dir}")


if __name__ == "__main__":
    main()
