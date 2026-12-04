"""Regenerate the four paper figures from saved results/ artifacts into outputs/figures/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (
    make_aaai_geometry_figure,
    make_aaai_task_figure,
    make_aaai_timing_figure,
    make_aaai_writer_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "figures",
        help="Directory where PDF figures will be written.",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    make_aaai_task_figure.main(out_dir / "fig1_task_schematic.pdf")
    make_aaai_timing_figure.main(out_dir / "fig2_triple_dissociation.pdf")
    make_aaai_writer_figure.main(out_dir / "fig3_writer_decomposition.pdf")
    make_aaai_geometry_figure.main(out_dir / "fig4_taxonomy.pdf")


if __name__ == "__main__":
    main()
