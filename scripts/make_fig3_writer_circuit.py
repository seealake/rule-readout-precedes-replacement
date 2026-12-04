"""Build Figure 3: Gemma 4B writer circuit and early-pathway mediation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
CIRCUIT = ROOT / "results" / "circuit_path_4b" / "20260418_stageb_formal"
INTERCHANGE = ROOT / "results" / "per_head_interchange" / "20260416_215900"
ABLATION = ROOT / "results" / "per_head_ablation" / "formal_run_resume"
CEILING = ROOT / "results" / "direction3_linear_ceiling" / "20260412_093331"
REPORT = ROOT / "results" / "rebuttal_v1" / "report" / "report.json"
OUT = ROOT / "outputs" / "figures" / "fig3_writer_decomposition.pdf"

INK = "#1E2228"
BLUE = "#1F5685"
TEAL = "#257A63"
CRIMSON = "#C0412B"
AMBER = "#D97736"
SLATE = "#64748B"
GRAY = "#C4CBD4"
GRID = "#E5E7EB"


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=float)))


def _interchange_seeds(rows: list[dict[str, str]], layer: int, head: int) -> list[float]:
    return [
        float(row["interchange_flip_to_cf_rate"])
        for row in rows
        if int(row["layer"]) == layer and int(row["head"]) == head
    ]


def _best_interchange_by_seed(rows: list[dict[str, str]], layer: int) -> list[float]:
    grouped: dict[int, list[float]] = {}
    for row in rows:
        if int(row["layer"]) != layer:
            continue
        grouped.setdefault(int(row["seed"]), []).append(float(row["interchange_flip_to_cf_rate"]))
    return [max(grouped[seed]) for seed in sorted(grouped)]


def _summary_series(node: dict) -> tuple[float, float, float, list[float]]:
    seeds = [float(item["flip_to_cf_rate"]) for item in node["per_seed"]]
    return (
        float(node["pooled_flip_rate"]),
        float(node["pooled_wilson95_low"]),
        float(node["pooled_wilson95_high"]),
        seeds,
    )


def _variant_series(node: dict) -> tuple[float, float, float, list[float]]:
    seeds = [float(item["necessity_score"]) for item in node["per_seed"]]
    return (
        float(node["mean_necessity_score"]),
        float(node["bootstrap95"]["low"]),
        float(node["bootstrap95"]["high"]),
        seeds,
    )


def _draw_bar_panel(ax: plt.Axes, rows: list[dict], title: str) -> None:
    y = np.arange(len(rows))[::-1]
    for yi, row in zip(y, rows, strict=True):
        value = row["value"]
        low = row["low"]
        high = row["high"]
        color = row["color"]

        ax.barh(yi, value, height=0.58, color=color, alpha=0.88, edgecolor="none", zorder=2)

        # Hairline CI whisker when non-trivial interval exists
        has_whisker = high > low + 1e-4 or value > 0.01
        if has_whisker:
            ax.errorbar(
                value,
                yi,
                xerr=[[max(0.0, value - low)], [max(0.0, high - value)]],
                fmt="none",
                ecolor=INK,
                elinewidth=1.05,
                capsize=2.3,
                zorder=3,
            )

        text_x = (max(value, high) if has_whisker else value) + 0.032
        ax.text(text_x, yi, f"{value:.3f}", va="center", ha="left", fontsize=9.0, color=INK)

    ax.axvline(0.5, color="#9CA3AF", linestyle=(0, (3, 2)), linewidth=0.85, zorder=1)
    ax.set_xlim(-0.01, 1.24)
    ax.set_ylim(-0.55, len(rows) - 0.35)
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0.0", "0.5", "1.0"])
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_xlabel("Effect rate", fontsize=9.0, color=INK)
    ax.set_title(title, loc="left", fontsize=9.3, fontweight="bold", pad=4, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.tick_params(axis="y", length=0, labelsize=9.0, pad=3, colors=INK)
    ax.tick_params(axis="x", labelsize=9.0, colors=INK)


def _draw_bridge_panel(ax: plt.Axes, report: dict) -> None:
    conds = report["score_condition_followups"]["bridge"]["conditions"]
    specs = [
        ("L17\nwin.", "L17_answer_window_early", CRIMSON),
        ("+blk\nH3", "L17_answer_window_block_h3", AMBER),
        ("H3\nrep.", "L17_answer_window_transfer_h3", TEAL),
        ("+blk\nH0", "L17_answer_window_block_h0", SLATE),
        ("H0\nrep.", "L17_answer_window_transfer_h0", GRAY),
    ]
    x = np.arange(len(specs))
    means, err_lo, err_hi, colors, xlabels = [], [], [], [], []
    for lbl, key, col in specs:
        mc = conds[key]["pooled"]["all"]["margin_change"]
        m = float(mc["mean"])
        lo = float(mc["low"])
        hi = float(mc["high"])
        means.append(m)
        err_lo.append(max(0.0, m - lo))
        err_hi.append(max(0.0, hi - m))
        colors.append(col)
        xlabels.append(lbl)

    ax.axhline(0.0, color="#6A7078", linewidth=0.85, zorder=1)
    ax.bar(x, means, width=0.56, color=colors, alpha=0.90, zorder=2)
    ax.errorbar(
        x,
        means,
        yerr=[err_lo, err_hi],
        fmt="none",
        ecolor=INK,
        elinewidth=1.05,
        capsize=2.4,
        zorder=3,
    )
    for xi, m, hi, lo in zip(x, means, err_hi, err_lo, strict=True):
        if m >= 0:
            ax.text(xi, m + hi + 0.06, f"{m:.2f}", ha="center", va="bottom", fontsize=9.0, color=INK)
        else:
            ax.text(xi, m - lo - 0.09, f"{m:.2f}", ha="center", va="top", fontsize=9.0, color=INK)

    blk_nats = float(
        report["score_condition_followups"]["bridge"]["bridges"]["L17_answer_window"]["blocked_by_h3"]["pooled"]["all"][
            "margin"
        ]["mean"]
    )
    trajs = report["score_condition_followups"]["readout"]["pooled_trajectories"]
    traj_l17 = {
        int(row["layer"]): float(row["summary"]["all"]["metrics"]["edited_predicts_cf"]["mean"])
        for row in trajs
        if row["condition"] == "L17_answer_window_early" and row["position"] == "final_prompt"
    }
    p17 = f"{traj_l17[17]:.2f}".lstrip("0")
    p23 = f"{traj_l17[23]:.2f}".lstrip("0")
    ax.text(
        2.0,
        3.02,
        f"blk: \u2212{blk_nats:.2f} nats\n" + rf"probe: {p17}$\to${p23}",
        ha="center",
        va="bottom",
        fontsize=9.0,
        color=BLUE,
        fontweight="semibold",
        linespacing=1.18,
    )

    ax.set_xticks(x, xlabels)
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.set_ylim(-0.45, 3.92)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_ylabel("Log-odds shift (nats)", fontsize=9.0, labelpad=2, color=INK)
    ax.set_title(r"(c) L17$\to$L23 H3 path", loc="left", fontsize=9.3, fontweight="bold", pad=4, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.0, colors=INK)


def main(out_path: Path | None = None) -> None:
    target = Path(out_path) if out_path else OUT
    circuit = json.loads((CIRCUIT / "summary.json").read_text(encoding="utf-8"))
    ceiling = json.loads((CEILING / "summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((ABLATION / "summary.json").read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))

    whole = _summary_series(ceiling["c3_1"]["whole_residual"])
    canonical = _variant_series(circuit["variant_crosscheck"]["canonical"])
    filler = _variant_series(circuit["variant_crosscheck"]["filler_padded"])
    special = _variant_series(circuit["variant_crosscheck"]["switch_special"])
    query = _summary_series(circuit["source_decomposition"]["query_only"])
    definitions = _summary_series(circuit["source_decomposition"]["kv_definition_only"])
    direct = _summary_series(circuit["mediation"]["direct_h3"])
    l24_window = _summary_series(circuit["mediation"]["l24_window"])

    with (INTERCHANGE / "per_head_interchange_rows.csv").open(newline="", encoding="utf-8") as handle:
        interchange_rows = list(csv.DictReader(handle))
    h3_interchange = _interchange_seeds(interchange_rows, 23, 3)
    l24_interchange = _best_interchange_by_seed(interchange_rows, 24)
    l24_ablate_top = ablation["aggregate"]["layers"]["layer_24"]["top_head_rate_summary"]

    left_rows = [
        {"label": "Whole L23", "value": whole[0], "low": whole[1], "high": whole[2], "color": BLUE},
        {"label": "Drop: H3 abl.", "value": canonical[0], "low": canonical[1], "high": canonical[2], "color": BLUE},
        {"label": "H3 window", "value": _mean(h3_interchange), "low": min(h3_interchange), "high": max(h3_interchange), "color": BLUE},
        {"label": "H3 marker", "value": 0.0, "low": 0.0, "high": 0.0, "color": GRAY},
        {"label": "Drop: L24 abl.", "value": float(l24_ablate_top["seed_mean"]), "low": float(l24_ablate_top["seed_bootstrap95"]["low"]), "high": float(l24_ablate_top["seed_bootstrap95"]["high"]), "color": GRAY},
        {"label": "L24 interch.", "value": _mean(l24_interchange), "low": min(l24_interchange), "high": max(l24_interchange), "color": GRAY},
    ]

    right_rows = [
        {"label": "Def. K/V", "value": definitions[0], "low": definitions[1], "high": definitions[2], "color": TEAL},
        {"label": "Q-proj. only", "value": query[0], "low": query[1], "high": query[2], "color": GRAY},
        {"label": "L24+ zero", "value": direct[0], "low": direct[1], "high": direct[2], "color": TEAL},
        {"label": "L25+ zero", "value": l24_window[0], "low": l24_window[1], "high": l24_window[2], "color": TEAL},
        {"label": "Drop: H3 fill.", "value": filler[0], "low": filler[1], "high": filler[2], "color": BLUE},
        {"label": "Drop: H3 spec.", "value": special[0], "low": special[1], "high": special[2], "color": BLUE},
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.85,
    })
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.86, 2.38),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.04]},
    )
    _draw_bar_panel(axes[0], left_rows, "(a) L23 component tests")
    _draw_bar_panel(axes[1], right_rows, "(b) Source & route")
    _draw_bridge_panel(axes[2], report)

    handles = [
        Patch(facecolor=BLUE, alpha=0.88, label="L23 / H3 mechanism"),
        Patch(facecolor=TEAL, alpha=0.88, label="Source / route"),
        Patch(facecolor=GRAY, alpha=0.88, label="Null control"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=9.0, columnspacing=1.1, handletextpad=0.4, bbox_to_anchor=(0.06, 0.995))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.20, top=0.79, wspace=0.70)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Output PDF path")
    main(parser.parse_args().out)
