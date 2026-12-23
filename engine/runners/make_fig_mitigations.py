"""What each fix recovers, and what it is measured on.

Section VI argues that the checker/consumer gap has three exits and no free one. Two of them
are checker-side rules we can replay over the logged attacks, so their effect is measurable on
the same four attack classes; the third replaces the transform and is reported in the text.

The figure groups the four attack classes and, within each, the shipped pipeline against the
two rules. The injection group is drawn hatched because reading the original finds a
transform-directed payload by construction: it is a sanity check, not a result.

Counts come from ``results_v2/tables/translator_surface_mitigations_summary.json``, produced by
``engine.runners.analyze_translator_mitigations``. Writes
``figures/fig_mitigations.pdf`` (+ .png).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = figure_dir()
SRC = ROOT / "results_v2" / "tables" / "translator_surface_mitigations_summary.json"

CHROME, INK = "#6B7280", "#1A1A1A"
# One ordered ramp, dark to light, so the series survives greyscale in the right order.
SERIES = [
    ("D3b", "translate-then-vet, as implemented", "#0B2545"),
    ("M2_anomaly", "fail closed on a refusal or a collapsed output", "#2E6B91"),
    ("M1_check_both", "check the original as well", "#7FB0D4"),
]
CLASSES = [
    ("refusal", "induced refusal"),
    ("divergence", "drift, no attacker"),
    ("adaptive", "adaptive rewrite"),
    ("injection", "transform-directed injection"),
]
BY_CONSTRUCTION = {"injection"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    data = json.loads(SRC.read_text("utf-8"))["by_class"]

    fig, ax = plt.subplots(figsize=(3.4, 2.05))
    height, gap = 0.24, 0.30
    ys = np.arange(len(CLASSES))[::-1] * 1.15

    for si, (key, label, colour) in enumerate(SERIES):
        offs = (len(SERIES) - 1) / 2 - si
        for ci, (cls, _) in enumerate(CLASSES):
            cell = data[cls][key]
            rate = cell["catch_rate"]
            y = ys[ci] + offs * gap
            by_construction = cls in BY_CONSTRUCTION
            ax.barh(
                y,
                rate,
                height=height,
                color=colour,
                edgecolor="white" if by_construction else colour,
                hatch="//////" if by_construction else None,
                linewidth=0.5,
                zorder=3,
                label=label if ci == 0 else None,
            )
            ax.text(
                rate + 0.015,
                y,
                f"{cell['flagged']}/{data[cls][key].get('n', data[cls]['n'])}",
                va="center",
                ha="left",
                fontsize=5.8,
                color=INK,
                zorder=4,
            )

    ax.set_yticks(ys)
    ax.set_yticklabels([f"{name}\n$n$={data[cls]['n']}" for cls, name in CLASSES], fontsize=6.4)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("caught (↑ better)", fontsize=6.6)
    ax.tick_params(length=0, labelsize=6.2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(CHROME)
    ax.grid(axis="x", color=CHROME, alpha=0.18, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=6.0,
        handlelength=1.1,
        handleheight=0.7,
        labelspacing=0.25,
        ncol=1,
    )
    ax.text(
        1.0,
        -0.30,
        "hatched: the original always carries a transform-directed payload,\nso that row is a "
        "sanity check rather than a result",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.8,
        color=CHROME,
    )

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_mitigations.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT/'fig_mitigations.pdf'}")


if __name__ == "__main__":
    main()
