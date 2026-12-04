"""Build Figure 1: paired-prompt, token-coverage, and depth overview."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "fig1_task_schematic.pdf"

INK = "#1E2228"
MUTED = "#5A6577"
BLUE = "#1F5685"
BLUE_LIGHT = "#EDF4F8"
CRIMSON = "#C0412B"
CRIMSON_LIGHT = "#FCEAE6"
CREAM = "#FBF5E4"
AMBER_EDGE = "#B78328"
TEAL = "#257A63"
TEAL_LIGHT = "#E6F3EE"
CARD_BG = "#F7F8FA"
GRAY_BAND = "#ECEFF3"
BORDER = "#BDC4CE"
PILL_BG = "#3D4652"


def round_box(ax, xy, wh, *, face, edge=BORDER, radius=0.018, lw=0.9, zorder=2):
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def straight_arrow(ax, start, end, color, lw=1.1, scale=9.0, zorder=4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            zorder=zorder,
        )
    )


def prompt_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) Paired Rule-Switching Prompt", loc="left", fontsize=9.8, fontweight="bold", pad=4, color=INK)

    cards = [
        {
            "y": 0.565,
            "title": "Base",
            "r2": r"R2: A$\to$X | B$\to$Y | C$\to$Z",
            "target": r"$\to$ Z",
            "accent": BLUE,
            "r2_fill": BLUE_LIGHT,
            "r2_edge": BLUE,
        },
        {
            "y": 0.025,
            "title": "Counterfactual",
            "r2": r"R2: A$\to$Z | B$\to$X | C$\to$Y",
            "target": r"$\to$ Y",
            "accent": CRIMSON,
            "r2_fill": CRIMSON_LIGHT,
            "r2_edge": CRIMSON,
        },
    ]

    for c in cards:
        y = c["y"]
        round_box(ax, (0.01, y), (0.98, 0.41), face=CARD_BG, edge=BORDER, radius=0.025, lw=0.9)
        ax.text(0.04, y + 0.365, c["title"], fontsize=9.3, fontweight="bold", color=c["accent"], va="center")
        ax.text(0.04, y + 0.300, "Use active mapping; output 1 symbol.", fontsize=9.0, color=MUTED, va="center")
        ax.text(0.04, y + 0.238, r"R1: A$\to$Z | B$\to$Y | C$\to$X", fontsize=9.0, color=MUTED, va="center")

        round_box(ax, (0.03, y + 0.145), (0.94, 0.068), face=c["r2_fill"], edge=c["r2_edge"], radius=0.015, lw=1.05, zorder=3)
        ax.text(0.045, y + 0.178, c["r2"], fontsize=9.0, fontweight="bold", color=c["accent"], va="center", zorder=4)
        ax.text(0.955, y + 0.178, "\u0394", fontsize=9.0, fontweight="bold", color=c["accent"], ha="right", va="center", zorder=4)

        ax.text(0.04, y + 0.098, r"Demo R1: A$\to$Z  |  Switch: R2, Q: C", fontsize=9.0, color=MUTED, va="center")
        ax.text(0.04, y + 0.035, "Output:", fontsize=9.0, fontweight="bold", color=c["accent"], va="center")
        ax.text(0.96, y + 0.035, c["target"], fontsize=9.1, fontweight="bold", color=c["accent"], ha="right", va="center")

    straight_arrow(ax, (0.28, 0.56), (0.28, 0.445), CRIMSON, lw=1.2)
    ax.text(0.31, 0.500, "only Rule 2 changes", fontsize=9.0, fontweight="semibold", color=CRIMSON, va="center")


def token_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(b) Prefill Token Coverage (4B idx.)", loc="left", fontsize=9.8, fontweight="bold", pad=4, color=INK)

    round_box(ax, (0.13, 0.77), (0.76, 0.16), face=BLUE_LIGHT, edge=BLUE, radius=0.025, lw=1.0)
    ax.text(0.51, 0.85, "Probe readout\nmarker 88 (or 94 check)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE)

    tokens = [
        (0.005, 0.085, "...", CARD_BG, BORDER, MUTED),
        (0.100, 0.100, "R1", CARD_BG, BORDER, MUTED),
        (0.210, 0.130, "R2\u0394", CRIMSON_LIGHT, CRIMSON, CRIMSON),
        (0.350, 0.075, "...", CARD_BG, BORDER, MUTED),
        (0.435, 0.210, "Output\n[88]", BLUE_LIGHT, BLUE, BLUE),
        (0.655, 0.060, ":", CRIMSON_LIGHT, CRIMSON, INK),
        (0.725, 0.075, "...", CRIMSON_LIGHT, CRIMSON, MUTED),
        (0.810, 0.115, "\\n\n[94]", CRIMSON_LIGHT, CRIMSON, CRIMSON),
    ]
    ty, th = 0.44, 0.165
    for x, w, lbl, bg, ed, tc in tokens:
        round_box(ax, (x, ty), (w, th), face=bg, edge=ed, radius=0.016, lw=0.95)
        ax.text(x + w / 2, ty + th / 2, lbl, ha="center", va="center", fontsize=9.0, fontweight="bold" if ed != BORDER else "normal", color=tc)

    ax.text(0.955, 0.68, "pred\n[95]", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEAL)
    straight_arrow(ax, (0.925, 0.56), (0.950, 0.61), TEAL, lw=1.05, scale=8.0)

    straight_arrow(ax, (0.51, 0.77), (0.54, 0.615), BLUE, lw=1.1)
    ax.annotate(
        "",
        xy=(0.865, 0.615),
        xytext=(0.64, 0.77),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.95, ls="--", connectionstyle="arc3,rad=-0.12"),
    )

    by = 0.39
    ax.plot([0.445, 0.445, 0.915, 0.915], [by + 0.035, by, by, by + 0.035], color=CRIMSON, lw=1.25)
    ax.plot([0.68, 0.68], [by, by - 0.035], color=CRIMSON, lw=1.25)

    round_box(ax, (0.13, 0.21), (0.84, 0.145), face=CRIMSON_LIGHT, edge=CRIMSON, radius=0.025, lw=1.0)
    ax.text(0.55, 0.282, "State replacement\nanswer window 88–94 (or 94)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CRIMSON)

    round_box(ax, (0.005, 0.02), (0.99, 0.14), face=PILL_BG, edge=PILL_BG, radius=0.03, lw=0.8)
    ax.text(0.50, 0.090, "Matched layer & rule switch;\nprobe & replacement tested separately", ha="center", va="center", fontsize=9.0, color="white", fontweight="semibold")


def depth_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(c) Depth Gap Across 5 Models", loc="left", fontsize=9.8, fontweight="bold", pad=4, color=INK)

    x0, x1 = 0.04, 0.96
    bar_w = x1 - x0

    # Horizontal track coordinates across normalized layer depth d = l / (L - 1)
    def px(frac: float) -> float:
        return x0 + frac * bar_w

    tracks = [
        # (label, read_layer, read_frac, repl_layer, repl_frac, gap_text, has_read)
        ("Gemma 4B (34L)", 5, 5 / 33, 23, 23 / 33, "18L gap", True),
        ("Gemma 12B (48L)", 5, 5 / 47, 29, 29 / 47, "24L gap", True),
        ("Qwen 3B (36L)", 0, 0 / 35, 31, 31 / 35, "31L gap", True),
        ("Mistral 7B (32L)", None, None, 20, 20 / 31, "late L20", False),
        ("Phi-3 mini (32L)", None, None, 20, 20 / 31, "late L20", False),
    ]

    ax.text((x0 + x1) / 2, 0.960, "Blue: readout  |  Red: replace", fontsize=9.0, color=MUTED, ha="center", va="center")

    ys = [0.83, 0.665, 0.50, 0.335, 0.17]
    for y, (name, rl, rf, cl, cf, gap_lbl, has_read) in zip(ys, tracks, strict=True):
        ax.text(x0, y + 0.056, name, fontsize=9.0, fontweight="bold", color=INK, ha="left", va="center")
        ax.text(x1, y + 0.056, gap_lbl, fontsize=9.0, fontweight="semibold", color=INK if has_read else MUTED, ha="right", va="center")

        # Background depth bar
        ax.add_patch(Rectangle((x0, y - 0.017), bar_w, 0.034, facecolor=GRAY_BAND, edgecolor=BORDER, linewidth=0.7, zorder=1))

        cx = px(cf)
        if has_read:
            rx = px(rf)
            # Early-readout-to-replacement separation span
            ax.add_patch(Rectangle((rx, y - 0.017), cx - rx, 0.034, facecolor=CREAM, edgecolor=AMBER_EDGE, linewidth=0.85, zorder=2))
            # Late effective zone
            ax.add_patch(Rectangle((cx, y - 0.017), x1 - cx, 0.034, facecolor=TEAL_LIGHT, edgecolor=TEAL, linewidth=0.85, zorder=2))
            # Readout marker
            ax.scatter([rx], [y], s=28, color=BLUE, edgecolor="white", linewidth=0.7, zorder=5)
            read_x_lbl = x0 if rl == 0 else max(x0 + 0.02, rx)
            read_ha = "left" if rl == 0 else "center"
            ax.text(read_x_lbl, y - 0.048, f"L{rl}", fontsize=9.0, fontweight="bold", color=BLUE, ha=read_ha, va="center")
        else:
            # Late effective zone for boundary-only replication models
            ax.add_patch(Rectangle((cx, y - 0.017), x1 - cx, 0.034, facecolor=TEAL_LIGHT, edgecolor=TEAL, linewidth=0.85, zorder=2))

        # Replacement boundary marker
        ax.scatter([cx], [y], s=30, color=CRIMSON, edgecolor="white", linewidth=0.7, zorder=5)
        ax.text(cx, y - 0.048, f"L{cl}", fontsize=9.0, fontweight="bold", color=CRIMSON, ha="center", va="center")

    # Axis guide + compact mid-layer note
    ax.text(x0, 0.032, "0%", fontsize=9.0, color=MUTED, ha="left", va="center")
    ax.text(0.50, 0.032, "L17 edit: +1.89 nats", fontsize=9.0, fontweight="semibold", color=BLUE, ha="center", va="center")
    ax.text(x1, 0.032, "100%", fontsize=9.0, color=MUTED, ha="right", va="center")


def main(out_path: Path | None = None) -> None:
    target = Path(out_path) if out_path else OUT
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.85,
    })
    fig = plt.figure(figsize=(6.86, 2.95))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.30, 1.32, 1.30], wspace=0.10)
    prompt_panel(fig.add_subplot(grid[0, 0]))
    token_panel(fig.add_subplot(grid[0, 1]))
    depth_panel(fig.add_subplot(grid[0, 2]))
    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.02, top=0.89)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Output PDF path")
    main(parser.parse_args().out)
