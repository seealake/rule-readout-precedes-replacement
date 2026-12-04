"""Build Figure 4: cross-model geometry, operators/OOD transfer, and alphabet scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEEP_DIVE = ROOT / "results" / "qwen_mechanism" / "20260418_stageb_formal" / "summary.json"
DIR3 = ROOT / "results" / "direction3_linear_ceiling" / "20260412_093331" / "summary.json"
MULTISITE = ROOT / "results" / "multi_site_ceiling_test" / "20260412_133300" / "summary.json"
PHASE_E4 = ROOT / "results" / "phase_e4" / "phase_e4_results.json"
STEP8_12B = ROOT / "results" / "phase2_diagnostics" / "20260411_034717" / "step8_12b_pc_contributions" / "summary.json"
STEP9_12B = ROOT / "results" / "phase2_diagnostics" / "20260411_step9_ood_fix_l29" / "step9_12b_ood_refit" / "summary.json"
STEP7_12B = ROOT / "results" / "phase2_diagnostics" / "20260411_034717" / "step7_12b_onset_sweep" / "summary.json"
PHI3 = ROOT / "results" / "olmo2_replication" / "formal_gate_first_local_retry" / "phi3_mini_4k_instruct" / "full_replication" / "summary.json"
FV_FAIL = ROOT / "results" / "fv_failure_analysis" / "formal_run" / "summary.json"
SCALE_MAIN = ROOT / "results" / "complexity_rank_relation_formal" / "20260412_041508" / "summary.json"
SCALE_10 = ROOT / "results" / "complexity_rank_relation_oos" / "20260414_004805" / "summary.json"
OUT = ROOT / "outputs" / "figures" / "fig4_taxonomy.pdf"

INK = "#1E2228"
BLUE = "#1D4E89"
TEAL = "#257A63"
PURPLE = "#6B4C9A"
CRIMSON = "#C83E2B"
AMBER = "#D97736"
SLATE = "#64748B"
GRAY = "#94A3B8"
GRID = "#ECEFF3"


def load_rank_curve(aggregate: dict, *, max_rank: int = 64) -> tuple[list[int], list[float]]:
    ranks = sorted(
        int(key.removeprefix("rank_"))
        for key in aggregate
        if key.startswith("rank_") and int(key.removeprefix("rank_")) <= max_rank
    )
    flips = [float(aggregate[f"rank_{rank}"]["pooled_flip_rate"]) for rank in ranks]
    return ranks, flips


def main(out_path: Path | None = None) -> None:
    target = Path(out_path) if out_path else OUT
    deep = json.loads(DEEP_DIVE.read_text(encoding="utf-8"))
    dir3 = json.loads(DIR3.read_text(encoding="utf-8"))
    multisite = json.loads(MULTISITE.read_text(encoding="utf-8"))
    e4 = json.loads(PHASE_E4.read_text(encoding="utf-8"))
    s8_12b = json.loads(STEP8_12B.read_text(encoding="utf-8"))
    s9_12b = json.loads(STEP9_12B.read_text(encoding="utf-8"))
    c12b = json.loads(STEP7_12B.read_text(encoding="utf-8"))
    phi3 = json.loads(PHI3.read_text(encoding="utf-8"))
    fv = json.loads(FV_FAIL.read_text(encoding="utf-8"))
    scale_main = json.loads(SCALE_MAIN.read_text(encoding="utf-8"))
    scale_10 = json.loads(SCALE_10.read_text(encoding="utf-8"))

    # Panel (a) data across all 5 checkpoints
    g4b_ranks, g4b_flips = load_rank_curve(dir3["c3_1"]["aggregate_rank_metrics"], max_rank=64)
    keep_ranks = [1, 2, 4, 6, 8, 12, 16, 32, 64]
    g4b_map = dict(zip(g4b_ranks, g4b_flips, strict=True))
    g4b_curve = (keep_ranks, [g4b_map[r] for r in keep_ranks])

    g12b_ranks = [1, 2, 3, 4, 5, 6]
    g12b_flips = [float(s8_12b["cumulative"][f"pc1_to_pc{r}"]["flip_to_cf_rate"]) for r in g12b_ranks]

    # Legacy fixed L29 whole-state for Gemma 12B (.778)
    g12b_l29_wr = float(c12b["per_layer"]["layer_29"]["flip_to_cf_rate"])

    curves = {
        "Gemma 4B": g4b_curve,
        "Gemma 12B": (g12b_ranks, g12b_flips),
        "Mistral 7B": load_rank_curve(deep["mistral_suite"]["aggregate_rank_metrics"]),
        "Qwen 3B": load_rank_curve(deep["qwen_suite"]["aggregate_rank_metrics"]),
    }
    colors = {
        "Gemma 4B": BLUE,
        "Gemma 12B": PURPLE,
        "Mistral 7B": TEAL,
        "Qwen 3B": CRIMSON,
        "Phi-3 mini": SLATE,
    }
    ceilings = {
        "Gemma 4B": float(dir3["c3_1"]["whole_residual"]["pooled_flip_rate"]),
        "Gemma 12B": g12b_l29_wr,
        "Mistral 7B": float(deep["mistral_suite"]["whole_residual"]["pooled_flip_rate"]),
        "Qwen 3B": float(deep["qwen_suite"]["whole_residual"]["pooled_flip_rate"]),
        "Phi-3 mini": float(phi3["whole_residual"]["pooled_flip_rate"]),
    }
    pca90 = {
        "Gemma 4B": int(round(float(deep["reference_4b"]["intrinsic_dimension"]["pca_rank_90"]))),
        "Mistral 7B": int(round(float(deep["mistral_suite"]["intrinsic_dimension"]["pca_rank_90"]["mean"]))),
        "Qwen 3B": int(round(float(deep["qwen_suite"]["intrinsic_dimension"]["pca_rank_90"]["mean"]))),
    }
    phi3_r2 = float(phi3["rank2"]["pooled_flip_rate"])
    l23_l24_r2 = float(multisite["aggregate_layer_conditions"]["joint_window_l23_l24"]["pooled_flip_rate"])

    # Panel (b) data: Multi-model operators & OOD transfer (G4B, G12B, Q3B)
    e4_xfer = float(e4["variants"]["symbol"]["layers"]["23"]["id_direct_rank2"]["flip_to_cf_rate"])
    s9_xfer = float(s9_12b["variants"]["symbol"]["id_direct"]["flip_to_cf_rate"])
    if abs(e4_xfer - s9_xfer) >= 1e-9:
        raise ValueError(f"Expected matching 4B/12B direct symbol transfer rates, got {e4_xfer} vs {s9_xfer}")

    bar_rows = [
        {"label": "G4B SVD r2", "val": float(fv["progression"]["rank2_oracle"]["pooled_flip_rate"]), "color": BLUE},
        {"label": "G4B Sym. refit", "val": float(e4["variants"]["symbol"]["layers"]["23"]["refit_components"]["pc1_pc2"]["flip_to_cf_rate"]), "color": TEAL},
        {"label": "G12B Sym. refit", "val": float(s9_12b["variants"]["symbol"]["ood_refit"]["flip_to_cf_rate"]), "color": PURPLE},
        {"label": "G12B Paraphr.", "val": float(s9_12b["variants"]["paraphrase"]["id_direct"]["flip_to_cf_rate"]), "color": PURPLE},
        {"label": "G4B Norm mean", "val": float(fv["progression"]["fv_dir_full_norm"]["pooled_flip_rate"]), "color": AMBER},
        {"label": "G4B Ridge", "val": float(dir3["c3_2"]["aggregate_methods"]["linear_ridge"]["pooled_flip_rate"]), "color": AMBER},
        {"label": "Q3B Local AE", "val": float(deep["qwen_suite"]["autoencoder_best_flip"]["mean"]), "color": CRIMSON},
        {"label": "4B/12B Sym. xfer", "val": s9_xfer, "color": GRAY},
    ]

    # Panel (c) data: 3x3..10x10 alphabet scaling (Gemma 4B)
    scale_items = []
    for key in ["v2.2", "v2.2_4x4", "v2.2_5x5", "v2.2_6x6", "v2.2_7x7", "v2.2_8x8"]:
        node = scale_main["aggregates"][key]
        sats = [int(s["phase_c"]["saturation_rank_tost"]) for s in node["seed_summaries"]]
        scale_items.append((
            str(node["arity"]),
            float(np.mean(sats)),
            min(sats),
            max(sats),
            float(node["whole_residual_flip"]["mean"]),
        ))
    node10 = scale_10["aggregates"]["v2.2_10x10"]
    sats10 = [int(s["phase_c"]["saturation_rank_tost"]) for s in node10["seed_summaries"]]
    scale_items.append((
        str(node10["arity"]),
        float(np.mean(sats10)),
        min(sats10),
        max(sats10),
        float(node10["whole_residual_flip"]["mean"]),
    ))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.3,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.linewidth": 0.8,
    })

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3,
        figsize=(6.86, 2.46),
        gridspec_kw={"width_ratios": [1.16, 0.88, 0.90]},
    )

    # ── Panel (a): 5-model SVD curves vs Whole + r90 tags ────────────────
    for name, (ranks, flips) in curves.items():
        ax_a.plot(ranks, flips, color=colors[name], linewidth=1.9, zorder=3, clip_on=False)
        ax_a.scatter([ranks[0], ranks[1], ranks[-1]], [flips[0], flips[1], flips[-1]], s=13, color=colors[name], zorder=4, clip_on=False)

    # Phi-3 mini single tested r2 marker
    ax_a.scatter([2], [phi3_r2], s=22, marker="D", color=SLATE, edgecolor="white", linewidth=0.5, zorder=5, clip_on=False)
    ax_a.text(2.35, 0.105, "P3 r2", color=SLATE, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    whole_x = 180.0
    ax_a.axvline(105.0, color="#CBD5E1", linewidth=0.85, linestyle="--", zorder=1)
    short = {"Gemma 12B": "12B", "Phi-3 mini": "P3", "Gemma 4B": "4B", "Mistral 7B": "M7B", "Qwen 3B": "Q3B"}
    whole_y = {
        "Gemma 12B": 0.84,
        "Phi-3 mini": 0.70,
        "Gemma 4B": 0.56,
        "Mistral 7B": 0.42,
        "Qwen 3B": 0.28,
    }
    for name in ["Gemma 12B", "Phi-3 mini", "Gemma 4B", "Mistral 7B", "Qwen 3B"]:
        c = colors[name]
        cy = ceilings[name]
        ax_a.scatter([whole_x], [cy], s=22, color=c, edgecolor="white", linewidth=0.55, zorder=4, clip_on=False)
        wy = whole_y[name]
        ax_a.plot([whole_x * 1.10, whole_x * 1.38], [cy, wy], color=c, lw=0.75, alpha=0.8)
        ax_a.text(
            whole_x * 1.44, wy,
            short[name],
            color=c, fontsize=9.0, fontweight="bold", va="center", ha="left",
        )

    ax_a.text(2.35, 0.595, f"G4B (r90={pca90['Gemma 4B']})", color=BLUE, fontsize=9.0, fontweight="bold", ha="left")
    ax_a.text(5.0, 0.220, "G12B", color=PURPLE, fontsize=9.0, fontweight="bold", ha="left")
    ax_a.text(3.6, 0.455, f"M7B (r90={pca90['Mistral 7B']})", color=TEAL, fontsize=9.0, fontweight="bold", ha="left")
    ax_a.text(5.8, 0.045, f"Q3B (r90={pca90['Qwen 3B']})", color=CRIMSON, fontsize=9.0, fontweight="bold", ha="left")

    ax_a.scatter([2], [l23_l24_r2], s=28, facecolors="white", edgecolors=BLUE, linewidth=1.5, zorder=5, clip_on=False)
    ax_a.annotate("", xy=(2, l23_l24_r2 - 0.028), xytext=(2, g4b_map[2] + 0.025), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.95), zorder=4)
    ax_a.text(2.45, l23_l24_r2 + 0.015, "G4B L23+24", fontsize=9.0, fontweight="bold", color=BLUE, va="center", ha="left")

    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks([1, 2, 4, 8, 16, 32, 64, int(whole_x)])
    ax_a.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "All"])
    ax_a.set_xlim(0.82, 520)
    ax_a.set_ylim(-0.06, 0.90)
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75])
    ax_a.set_xlabel("SVD rank (vs. whole)", color=INK)
    ax_a.set_ylabel("Actual-flip rate", color=INK)
    ax_a.set_title("(a) 5-model compression", loc="left", fontweight="bold", pad=5, color=INK)
    ax_a.grid(axis="y", color=GRID, linewidth=0.7)
    ax_a.set_axisbelow(True)
    ax_a.spines[["top", "right"]].set_visible(False)

    # ── Panel (b): Multi-model operators & OOD transfer ──────────────────
    yb = np.arange(len(bar_rows))[::-1]
    for yi, row in zip(yb, bar_rows, strict=True):
        val = row["val"]
        ax_b.barh(yi, val, height=0.64, color=row["color"], alpha=0.90, edgecolor="none", zorder=2)
        ax_b.text(val + 0.030, yi, f".{int(round(val * 1000)):03d}" if val < 1 else "1.00", va="center", ha="left", fontsize=9.0, color=INK)

    ax_b.axvline(0.5, color="#CBD5E1", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax_b.set_yticks(yb, [r["label"] for r in bar_rows])
    ax_b.set_xlim(0.0, 1.18)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_b.set_xlabel("Actual-flip rate", color=INK)
    ax_b.set_title("(b) Operators & OOD (3 models)", loc="left", fontweight="bold", pad=5, color=INK)
    ax_b.grid(axis="x", color=GRID, linewidth=0.7)
    ax_b.set_axisbelow(True)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.spines["left"].set_color("#CBD5E1")
    ax_b.tick_params(axis="y", length=0, pad=3, labelsize=9.0)

    # ── Panel (c): Alphabet scaling at fixed L23 boundary ────────────────
    xc = np.arange(len(scale_items))
    sat_means = [it[1] for it in scale_items]
    sat_lo = [it[1] - it[2] for it in scale_items]
    sat_hi = [it[3] - it[1] for it in scale_items]
    wr_vals = [it[4] for it in scale_items]

    ax_c.bar(xc, sat_means, width=0.56, color=BLUE, alpha=0.82, zorder=2)
    ax_c.errorbar(xc, sat_means, yerr=[sat_lo, sat_hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.0, zorder=3)
    ax_c.set_xticks(xc, [it[0] for it in scale_items])
    ax_c.set_ylim(0, 17.8)
    ax_c.set_yticks([0, 4, 8, 12])
    ax_c.set_xlabel(r"Alphabet arity ($k \times k$)", color=INK)
    ax_c.set_ylabel("Saturation rank", color=BLUE, labelpad=2)
    ax_c.tick_params(axis="y", colors=BLUE)
    ax_c.grid(axis="y", color=GRID, linewidth=0.7)
    ax_c.set_axisbelow(True)
    ax_c.spines["top"].set_visible(False)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(xc, wr_vals, color=TEAL, marker="o", markersize=3.2, markeredgecolor="white", markeredgewidth=0.5, linewidth=1.8, zorder=4)
    ax_c2.set_ylim(0.0, 1.08)
    ax_c2.set_yticks([0.0, 0.5, 1.0])
    ax_c2.set_ylabel("L23 whole WR", color=TEAL, labelpad=2)
    ax_c2.tick_params(axis="y", colors=TEAL)
    ax_c2.spines["top"].set_visible(False)
    ax_c.text(3.0, 16.2, "Boundary = L23", fontsize=9.0, fontweight="bold", color=TEAL, ha="center", va="center")
    ax_c.set_title("(c) Alphabet scaling (G4B)", loc="left", fontweight="bold", pad=5, color=INK)

    fig.subplots_adjust(left=0.070, right=0.928, bottom=0.195, top=0.86, wspace=0.78)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Output PDF path")
    main(parser.parse_args().out)
