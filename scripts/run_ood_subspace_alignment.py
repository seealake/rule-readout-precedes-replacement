"""OOD refit and subspace-alignment analysis for late rule-state mechanisms.

F1: Refit late PCA rank-2 and local sparse_1024 AEs on each OOD surface.
F2: Measure ID-vs-OOD subspace mismatch via principal angles / overlap /
Procrustes alignment and evaluate flip recovery before vs after alignment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes, subspace_angles


OOD_VARIANTS = ["paraphrase", "symbol", "prompt_format"]
LATE_LAYERS = [23, 24]
TRAIN_SAMPLES = 2000
TEST_SAMPLES = 90
LOCAL_MODEL_NAME = "sparse_1024"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/ood_subspace_alignment"),
        help="Directory for OOD refit outputs (defaults to runs/ood_subspace_alignment).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from src.runtime import configure_hf_environment

    configure_hf_environment()

    from src.datasets.ruleswitch.generator import generate_dataset, generate_ood_dataset
    from src.interventions.experiment_utils import (
        LOCAL_AE_SPECS,
        build_local_autoencoder,
        collect_paired_token_activations,
        compute_gold_token_ids,
        compute_pca_basis,
        compute_projection_r2,
        compute_reconstruction_cosine,
        encode_latents,
        generate_baseline_outputs,
        reconstruct_from_latent_subset,
        run_answer_onset_delta_intervention,
        run_latent_intervention,
        train_autoencoder,
    )
    from src.models.hf_wrapper import load_model

    output_dir = Path(args.output_dir)
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "phase_e4_results.json"

    print("=" * 70)
    print("PHASE E4: OOD refit + subspace alignment")
    print("=" * 70)

    if results_path.exists():
        with open(results_path, encoding="utf-8") as handle:
            results = json.load(handle)
    else:
        results = {
            "config": {
                "ood_variants": OOD_VARIANTS,
                "late_layers": LATE_LAYERS,
                "train_samples": TRAIN_SAMPLES,
                "test_samples": TEST_SAMPLES,
                "local_model": LOCAL_MODEL_NAME,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "id_reference": {},
            "variants": {},
        }

    print("\nLoading model...")
    model, tokenizer = load_model(model_id="google/gemma-3-4b-it")
    try:
        print("Collecting ID reference subspaces...")
        id_train = generate_dataset(n_samples=TRAIN_SAMPLES, seed=42, task_version="v2.2")
        id_state: dict[int, dict[str, np.ndarray | float]] = {}
        for layer_idx in LATE_LAYERS:
            train_base, train_cf = collect_paired_token_activations(
                model,
                tokenizer,
                id_train,
                layer_idx=layer_idx,
                hook_point="resid_post",
                desc_prefix=f"ID L{layer_idx}",
            )
            pca_info = compute_pca_basis(train_base, train_cf, rank=16)
            id_state[layer_idx] = {
                "train_base": train_base,
                "train_cf": train_cf,
                "v2": pca_info["Vt"][:2],
            }
            results["id_reference"][str(layer_idx)] = {
                "pca_rank2_explained_var": float(_safe_second_explained_var(pca_info["explained_variance"])),
            }
            _save_json(results_path, results)

        for variant in OOD_VARIANTS:
            print(f"\n===== OOD variant: {variant} =====")
            variant_results = results["variants"].setdefault(variant, {"layers": {}})
            train_data = generate_ood_dataset(
                variant=variant,
                n_samples=TRAIN_SAMPLES,
                seed=42,
                task_version="v2.2",
                exhaustive=False,
            )
            test_data = generate_ood_dataset(
                variant=variant,
                n_samples=TEST_SAMPLES,
                seed=99,
                task_version="v2.2",
                exhaustive=False,
            )
            baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=8)
            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            for layer_idx in LATE_LAYERS:
                if str(layer_idx) in variant_results["layers"]:
                    print(f"  Layer {layer_idx}: reuse saved results")
                    continue

                print(f"  Layer {layer_idx}: collect OOD activations")
                train_base, train_cf = collect_paired_token_activations(
                    model,
                    tokenizer,
                    train_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    desc_prefix=f"{variant} train L{layer_idx}",
                )
                test_base, test_cf = collect_paired_token_activations(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    desc_prefix=f"{variant} test L{layer_idx}",
                )

                true_diff = test_cf - test_base
                train_diff = train_cf - train_base
                pca_info = compute_pca_basis(train_base, train_cf, rank=16)
                ood_v2 = pca_info["Vt"][:2]
                id_v2 = id_state[layer_idx]["v2"]

                refit_components = _evaluate_refit_components(
                    model,
                    tokenizer,
                    test_data,
                    baseline_outputs,
                    gold_base_ids,
                    gold_cf_ids,
                    layer_idx,
                    true_diff,
                    ood_v2,
                )

                id_direct_delta = (true_diff @ id_v2.T) @ id_v2
                id_direct_metrics = run_answer_onset_delta_intervention(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    deltas=id_direct_delta,
                    baseline_outputs=baseline_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                )

                alignment = _compute_alignment_metrics(id_v2, ood_v2, train_diff, true_diff)
                aligned_metrics = run_answer_onset_delta_intervention(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=layer_idx,
                    hook_point="resid_post",
                    deltas=alignment["aligned_delta_test"],
                    baseline_outputs=baseline_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                )

                print(f"    Refit rank-2 flip={refit_components['pc1_pc2']['flip_to_cf_rate']:.3f}")
                print(
                    f"    ID-direct flip={id_direct_metrics['flip_to_cf_rate']:.3f} | "
                    f"aligned flip={aligned_metrics['flip_to_cf_rate']:.3f}"
                )

                local_result = _run_refit_local_ae(
                    model,
                    tokenizer,
                    train_base,
                    train_cf,
                    test_base,
                    test_cf,
                    test_data,
                    baseline_outputs,
                    gold_base_ids,
                    gold_cf_ids,
                    layer_idx,
                    variant,
                    ood_v2,
                    model_dir,
                )
                print(
                    f"    Local recon flip={local_result['recon_chain']['flip_to_cf_rate']:.3f} | "
                    f"latent flip={local_result['latent_full_set']['flip_to_cf_rate']:.3f}"
                )

                variant_results["layers"][str(layer_idx)] = {
                    "pca_rank2_explained_var": float(_safe_second_explained_var(pca_info["explained_variance"])),
                    "id_direct_rank2": id_direct_metrics,
                    "refit_components": refit_components,
                    "alignment": {
                        "principal_angles_deg": alignment["principal_angles_deg"],
                        "subspace_overlap": alignment["subspace_overlap"],
                        "procrustes_disparity": alignment["procrustes_disparity"],
                        "aligned_to_id": aligned_metrics,
                    },
                    "local_ae": local_result,
                }
                _save_json(results_path, results)

        _plot_refit_summary(results, output_dir / "phase_e4_refit_summary.png")
        _plot_alignment_summary(results, output_dir / "phase_e4_alignment_summary.png")
        print(f"\nSaved: {results_path}")
        print(f"Saved: {output_dir / 'phase_e4_refit_summary.png'}")
        print(f"Saved: {output_dir / 'phase_e4_alignment_summary.png'}")
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _safe_second_explained_var(explained_variance: list[float]) -> float:
    if not explained_variance:
        return 0.0
    if len(explained_variance) == 1:
        return float(explained_variance[0])
    return float(explained_variance[1])


def _evaluate_refit_components(
    model,
    tokenizer,
    test_data,
    baseline_outputs,
    gold_base_ids,
    gold_cf_ids,
    layer_idx: int,
    true_diff: np.ndarray,
    basis_v2: np.ndarray,
) -> dict[str, dict[str, float]]:
    from src.interventions.experiment_utils import run_answer_onset_delta_intervention

    v1 = basis_v2[0:1]
    v_second = basis_v2[1:2]
    pc1_delta = np.outer(true_diff @ v1.T, v1).reshape(true_diff.shape)
    pc2_delta = np.outer(true_diff @ v_second.T, v_second).reshape(true_diff.shape)
    rank2_delta = (true_diff @ basis_v2.T) @ basis_v2
    orth_delta = true_diff - rank2_delta

    return {
        "pc1_only": run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=pc1_delta,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
        ),
        "pc2_only": run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=pc2_delta,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
        ),
        "pc1_pc2": run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=rank2_delta,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
        ),
        "orthogonal_complement": run_answer_onset_delta_intervention(
            model,
            tokenizer,
            test_data,
            layer_idx=layer_idx,
            hook_point="resid_post",
            deltas=orth_delta,
            baseline_outputs=baseline_outputs,
            gold_base_ids=gold_base_ids,
            gold_cf_ids=gold_cf_ids,
        ),
    }


def _compute_alignment_metrics(
    id_v2: np.ndarray,
    ood_v2: np.ndarray,
    train_diff: np.ndarray,
    test_diff: np.ndarray,
) -> dict[str, object]:
    principal = np.degrees(subspace_angles(id_v2.T, ood_v2.T))
    singular = np.linalg.svd(id_v2 @ ood_v2.T, compute_uv=False)
    overlap = float(np.mean(np.clip(singular, 0.0, 1.0) ** 2))

    id_coords_train = train_diff @ id_v2.T
    ood_coords_train = train_diff @ ood_v2.T
    rotation, _ = orthogonal_procrustes(ood_coords_train, id_coords_train)
    disparity = float(np.linalg.norm(ood_coords_train @ rotation - id_coords_train) / np.sqrt(len(train_diff)))

    aligned_delta_test = (test_diff @ ood_v2.T) @ rotation @ id_v2
    return {
        "principal_angles_deg": [float(value) for value in sorted(principal)],
        "subspace_overlap": overlap,
        "procrustes_disparity": disparity,
        "aligned_delta_test": aligned_delta_test,
    }


def _run_refit_local_ae(
    model,
    tokenizer,
    train_base: np.ndarray,
    train_cf: np.ndarray,
    test_base: np.ndarray,
    test_cf: np.ndarray,
    test_data,
    baseline_outputs,
    gold_base_ids,
    gold_cf_ids,
    layer_idx: int,
    variant: str,
    basis_v2: np.ndarray,
    model_dir: Path,
) -> dict[str, object]:
    from src.interventions.experiment_utils import (
        LOCAL_AE_SPECS,
        build_local_autoencoder,
        compute_projection_r2,
        compute_reconstruction_cosine,
        encode_latents,
        reconstruct_from_latent_subset,
        run_answer_onset_delta_intervention,
        run_latent_intervention,
        train_autoencoder,
    )

    checkpoint_path = model_dir / f"ood_{variant}_layer{layer_idx}_{LOCAL_MODEL_NAME}.pt"
    d_model = train_base.shape[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        autoencoder = build_local_autoencoder(LOCAL_MODEL_NAME, d_model)
        autoencoder.load_state_dict(checkpoint["state_dict"])
        autoencoder.to(device)
        autoencoder.eval()
        val_recon_loss = float(checkpoint["val_recon_loss"])
    else:
        spec = LOCAL_AE_SPECS[LOCAL_MODEL_NAME]
        autoencoder = build_local_autoencoder(LOCAL_MODEL_NAME, d_model)
        ae_train = np.concatenate([train_base, train_cf], axis=0)
        ae_val = np.concatenate([test_base, test_cf], axis=0)
        autoencoder, val_recon_loss = train_autoencoder(
            autoencoder,
            ae_train,
            ae_val,
            l1_weight=spec["l1_weight"],
            epochs=200,
            device=device,
        )
        torch.save(
            {
                "model_name": LOCAL_MODEL_NAME,
                "layer": layer_idx,
                "state_dict": autoencoder.state_dict(),
                "hidden_dim": spec["hidden_dim"],
                "val_recon_loss": float(val_recon_loss),
            },
            checkpoint_path,
        )

    test_z_base = encode_latents(autoencoder, test_base)
    test_z_cf = encode_latents(autoencoder, test_cf)
    all_features = list(range(test_z_base.shape[1]))
    true_diff = test_cf - test_base
    full_recon = reconstruct_from_latent_subset(autoencoder, test_z_base, test_z_cf, all_features)

    recon_metrics = run_answer_onset_delta_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        deltas=full_recon,
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
    )
    recon_metrics["pca_rank2_recovery"] = compute_projection_r2(true_diff, full_recon, basis_v2)["r2_mean"]
    recon_metrics["recon_cosine"] = compute_reconstruction_cosine(true_diff, full_recon)

    latent_metrics = run_latent_intervention(
        model,
        tokenizer,
        test_data,
        layer_idx=layer_idx,
        hook_point="resid_post",
        autoencoder=autoencoder,
        feature_indices=all_features,
        target_latents=test_z_cf,
        mode="interchange",
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
    )
    latent_metrics["pca_rank2_recovery"] = recon_metrics["pca_rank2_recovery"]
    latent_metrics["recon_cosine"] = recon_metrics["recon_cosine"]

    return {
        "model_name": LOCAL_MODEL_NAME,
        "hidden_dim": LOCAL_AE_SPECS[LOCAL_MODEL_NAME]["hidden_dim"],
        "val_recon_loss": float(val_recon_loss),
        "state_path": str(checkpoint_path),
        "recon_chain": recon_metrics,
        "latent_full_set": latent_metrics,
    }


def _plot_refit_summary(results: dict[str, object], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(LATE_LAYERS), figsize=(14, 4.5), sharey=True)
    if len(LATE_LAYERS) == 1:
        axes = [axes]

    methods = ["ID rank-2", "OOD rank-2", "local recon", "local latent"]
    colors = ["tab:gray", "tab:blue", "tab:green", "tab:orange"]

    for ax, layer_idx in zip(axes, LATE_LAYERS):
        x = np.arange(len(OOD_VARIANTS))
        width = 0.18
        for offset, (method, color) in enumerate(zip(methods, colors)):
            values = []
            for variant in OOD_VARIANTS:
                layer_result = results["variants"][variant]["layers"][str(layer_idx)]
                if method == "ID rank-2":
                    values.append(layer_result["id_direct_rank2"]["flip_to_cf_rate"])
                elif method == "OOD rank-2":
                    values.append(layer_result["refit_components"]["pc1_pc2"]["flip_to_cf_rate"])
                elif method == "local recon":
                    values.append(layer_result["local_ae"]["recon_chain"]["flip_to_cf_rate"])
                else:
                    values.append(layer_result["local_ae"]["latent_full_set"]["flip_to_cf_rate"])
            ax.bar(x + (offset - 1.5) * width, values, width=width, color=color, label=method)
        ax.set_title(f"Layer {layer_idx}")
        ax.set_xticks(x)
        ax.set_xticklabels(OOD_VARIANTS)
        ax.set_ylabel("flip_to_cf")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].legend(fontsize=8)
    plt.suptitle("Phase E4 OOD Refit Recovery")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_alignment_summary(results: dict[str, object], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    labels = []
    overlap_vals = []
    angle_vals = []
    before_vals = []
    after_vals = []
    refit_vals = []

    for layer_idx in LATE_LAYERS:
        for variant in OOD_VARIANTS:
            layer_result = results["variants"][variant]["layers"][str(layer_idx)]
            labels.append(f"L{layer_idx}\n{variant}")
            overlap_vals.append(layer_result["alignment"]["subspace_overlap"])
            angle_vals.append(max(layer_result["alignment"]["principal_angles_deg"]))
            before_vals.append(layer_result["id_direct_rank2"]["flip_to_cf_rate"])
            after_vals.append(layer_result["alignment"]["aligned_to_id"]["flip_to_cf_rate"])
            refit_vals.append(layer_result["refit_components"]["pc1_pc2"]["flip_to_cf_rate"])

    x = np.arange(len(labels))
    width = 0.24
    axes[0].bar(x - width / 2, overlap_vals, width=width, color="tab:blue", label="subspace overlap")
    axes[0].bar(x + width / 2, np.array(angle_vals) / 90.0, width=width, color="tab:red", label="max angle / 90")
    axes[0].set_title("ID vs OOD subspace mismatch")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - width, before_vals, width=width, color="tab:gray", label="before (ID)")
    axes[1].bar(x, after_vals, width=width, color="tab:green", label="after align")
    axes[1].bar(x + width, refit_vals, width=width, color="tab:orange", label="OOD refit")
    axes[1].set_title("Flip recovery before vs after alignment")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].set_ylabel("flip_to_cf")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_json(path: Path, payload: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


if __name__ == "__main__":
    main()
