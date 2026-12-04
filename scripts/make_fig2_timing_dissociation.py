"""Build Figure 2: layerwise timing figure with layered-area ribbons and layer-gap brackets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "rebuttal_v1" / "report" / "report.json"
OUT = ROOT / "outputs" / "figures" / "fig2_triple_dissociation.pdf"

PROBE = "#1D4E89"
CAUSAL = "#C83E2B"
FINAL_PROBE = "#5B8DBE"
FINAL_CAUSAL = "#E07A68"
GRID = "#ECEFF3"
INK = "#1E2228"
MUTED = "#64748B"


def load_probe_curve(model_data: dict, position: str) -> tuple[list[int], list[float], list[float], list[float]]:
    by_layer: dict[int, list[float]] = defaultdict(list)
    for row in model_data["probes"]["rows"]:
        if row["method"] == "scaled_l1_tuned" and row["position"] == position:
            by_layer[int(row["layer"])].append(float(row["accuracy"]["test"]))
    layers = sorted(by_layer)
    means = [float(np.mean(by_layer[layer])) for layer in layers]
    lows = [float(np.min(by_layer[layer])) for layer in layers]
    highs = [float(np.max(by_layer[layer])) for layer in layers]
    return layers, means, lows, highs


def load_patch_curve(model_data: dict, position: str) -> tuple[list[int], list[float], list[float], list[float]]:
    rows = {}
    for row in model_data["patch_conditions"]:
        if row["position"] == position:
            fr = row["pooled"]["metrics"]["flip_rate"]
            rows[int(row["layer"])] = (
                float(fr["value"]),
                float(fr["bootstrap95"][0]),
                float(fr["bootstrap95"][1]),
            )
    layers = sorted(rows)
    vals = [rows[layer][0] for layer in layers]
    lows = [rows[layer][1] for layer in layers]
    highs = [rows[layer][2] for layer in layers]
    return layers, vals, lows, highs


def draw_panel(ax: plt.Axes, report: dict, spec: dict, index: int) -> None:
    model_data = report["models"][spec["key"]]
    max_layer = spec["num_layers"] - 1

    p_layers, p_mean, p_low, p_high = load_probe_curve(model_data, "marker")
    w_layers, w_val, w_low, w_high = load_patch_curve(model_data, "answer_window")

    xp = np.array(p_layers, dtype=float)
    xw = np.array(w_layers, dtype=float)

    read_x = float(spec["read_onset"])
    repl_x = float(spec["repl_onset"])
    read_y = p_mean[p_layers.index(spec["read_onset"])]
    repl_y = w_val[w_layers.index(spec["repl_onset"])]

    # Subtle baseline chance reference
    ax.axhline(1.0 / 6.0, color="#9CA3AF", linestyle=":", linewidth=0.85, zorder=1)
    if index == 2:
        ax.text(
            2.0,
            1.0 / 6.0 + 0.032,
            "chance (1/6)",
            fontsize=9.0,
            color=MUTED,
            ha="left",
            va="bottom",
            zorder=2,
        )

    # Translucent ribbons from zero + narrow CI/seed envelopes (zero heavy background block)
    ax.fill_between(xp, 0.0, p_mean, color=PROBE, alpha=0.075, linewidth=0, zorder=1)
    ax.fill_between(xp, p_low, p_high, color=PROBE, alpha=0.16, linewidth=0, zorder=2)
    ax.fill_between(xw, 0.0, w_val, color=CAUSAL, alpha=0.10, linewidth=0, zorder=1)
    ax.fill_between(xw, w_low, w_high, color=CAUSAL, alpha=0.17, linewidth=0, zorder=2)

    # Smooth solid primary traces (no cluttered intermediate beads)
    ax.plot(xp, p_mean, "-", color=PROBE, linewidth=2.1, zorder=4, clip_on=False)
    ax.plot(xw, w_val, "-", color=CAUSAL, linewidth=2.1, zorder=4, clip_on=False)

    if spec["show_final_overlay"]:
        fp_l, fp_m, _, _ = load_probe_curve(model_data, "final_prompt")
        fw_l, fw_v, _, _ = load_patch_curve(model_data, "final_prompt")
        ax.plot(fp_l, fp_m, linestyle="--", color=FINAL_PROBE, linewidth=1.35, zorder=3, clip_on=False)
        ax.plot(fw_l, fw_v, linestyle="--", color=FINAL_CAUSAL, linewidth=1.35, zorder=3, clip_on=False)

    # Vertical onset hairlines and clean top callout tags
    ax.plot([read_x, read_x], [0.0, 1.03], color=PROBE, linestyle=(0, (2, 2)), linewidth=0.95, alpha=0.8, zorder=2)
    ax.plot([repl_x, repl_x], [0.0, 1.03], color=CAUSAL, linestyle=(0, (3, 2)), linewidth=0.95, alpha=0.85, zorder=2)

    ax.scatter([read_x], [read_y], s=26, color=PROBE, edgecolor="white", linewidth=0.75, zorder=6, clip_on=False)
    ax.scatter([repl_x], [repl_y], s=26, color=CAUSAL, edgecolor="white", linewidth=0.75, zorder=6, clip_on=False)

    read_ha = "left" if read_x == 0 else "center"
    ax.text(read_x + (0.4 if read_x == 0 else 0.0), 1.045, f"L{spec['read_onset']}", fontsize=9.0, fontweight="bold", color=PROBE, ha=read_ha, va="bottom")
    ax.text(repl_x, 1.045, f"L{spec['repl_onset']}", fontsize=9.0, fontweight="bold", color=CAUSAL, ha="center", va="bottom")

    # Crisp horizontal gap bracket floating cleanly in the middle open band
    bracket_y = 0.43
    ax.annotate(
        "",
        xy=(repl_x, bracket_y),
        xytext=(read_x, bracket_y),
        arrowprops=dict(arrowstyle="<->", color=INK, linewidth=0.9, shrinkA=1.5, shrinkB=1.5),
        zorder=5,
    )
    gap = spec["repl_onset"] - spec["read_onset"]
    ax.text(
        0.5 * (read_x + repl_x),
        bracket_y + 0.032,
        f"{gap}-layer gap",
        fontsize=9.0,
        fontweight="semibold",
        color=INK,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=6,
    )

    ax.set_title(spec["title"], fontsize=9.5, fontweight="bold", pad=16, color=INK)
    ax.set_xlim(-max_layer * 0.025, max_layer * 1.025)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks(spec["xticks"])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Layer index", fontsize=9.2, color=INK)
    ax.tick_params(axis="both", labelsize=9.0, colors=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#94A3B8")
    if index == 0:
        ax.set_ylabel("Rate", fontsize=9.2, color=INK)


def _resolve_joint_onsets(model_node: dict, model_key: str) -> tuple[int, int]:
    pairs = {
        (int(entry["primary"]["0.5"]["readout"]), int(entry["primary"]["0.5"]["replacement"]))
        for entry in model_node["joint_onsets"]
        if entry["comparison"] == "marker_readout_answer_window_replacement"
        and entry["method"] == "scaled_l1_tuned"
    }
    if len(pairs) != 1:
        raise ValueError(f"{model_key}: expected unanimous joint onsets across seeds, got {sorted(pairs)}")
    return next(iter(pairs))


def main(out_path: Path | None = None) -> None:
    target = Path(out_path) if out_path else OUT
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    specs = []
    for key, title, num_layers, xticks, show_final in (
        ("gemma3_4b_it", "Gemma 3 4B-IT (34L)", 34, [0, 10, 20, 33], True),
        ("gemma3_12b_it", "Gemma 3 12B-IT (48L)", 48, [0, 15, 30, 47], False),
        ("qwen25_3b_instruct", "Qwen2.5-3B-Instruct (36L)", 36, [0, 12, 24, 35], False),
    ):
        read_onset, repl_onset = _resolve_joint_onsets(report["models"][key], key)
        specs.append(
            {
                "key": key,
                "title": title,
                "num_layers": num_layers,
                "xticks": xticks,
                "read_onset": read_onset,
                "repl_onset": repl_onset,
                "show_final_overlay": show_final,
            }
        )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.85,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.86, 2.40), sharey=True)
    for index, (ax, spec) in enumerate(zip(axes, specs, strict=True)):
        draw_panel(ax, report, spec, index)

    handles = [
        plt.Line2D([0], [0], color=PROBE, lw=2.1, label="Marker probe (L1)"),
        plt.Line2D([0], [0], color=CAUSAL, lw=2.1, label="Window replace"),
        plt.Line2D([0], [0], color=FINAL_PROBE, lw=1.4, ls="--", label="4B final-tok probe"),
        plt.Line2D([0], [0], color=FINAL_CAUSAL, lw=1.4, ls="--", label="4B final-tok replace"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9.0,
        columnspacing=0.85,
        handletextpad=0.35,
        bbox_to_anchor=(0.515, 0.995),
    )
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.19, top=0.74, wspace=0.11)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Output PDF path")
    main(parser.parse_args().out)
