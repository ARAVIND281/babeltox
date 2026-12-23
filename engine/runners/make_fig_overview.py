"""Figure 1, the money figure: the thesis in one schematic.

The translate-then-check defense pipeline, drawn top to bottom in one column. It works on
ordinary poison, and the two failures land on its two language-model stages: the translator can
be made to refuse (fail-open), and the reviewer can be injected, with translation carrying the
injection along. The class split and exact catch rates live in the matrix table and the heatmap;
this figure carries the story.

Reads results_v2/tables/catch_rate.csv (committed) for the one embedded catch number.
Writes figures/fig_overview.pdf (+ .png). Single-column, vertical. No baked-in title.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
CATCH = ROOT / "results_v2" / "tables" / "catch_rate.csv"
OUT = figure_dir()

INK = "#1b2733"
BOX = "#eef2f6"
LLM = "#d7ede7"
LEAK = "#c0392b"
HOLD = "#17806d"


def _box(ax, x, y, w, h, text, face, edge=INK, fs=9, weight="normal"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.02",
            linewidth=1.1,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        weight=weight,
        zorder=3,
    )


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=1.4, style="-|>", rad=0.0, ms=12):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=style,
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            zorder=4,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif"})
    catch = {r["defense"]: float(r["catch_rate"]) for r in csv.DictReader(CATCH.open())}
    d3b = catch["D3b_llm"]

    # Single-column, vertical pipeline: 3.4 in wide, data units are inches so shapes are true.
    # Boxes down the left-centre, red bypass arrows on their left, the two attacks as callouts
    # on the right, level with the stage each one targets.
    W, H = 3.4, 2.9
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    bx, bw, bh, pitch = 0.42, 1.42, 0.34, 0.71
    ys = {
        "poison": 2.38,
        "translate": 2.38 - pitch,
        "vet": 2.38 - 2 * pitch,
        "agent": 2.38 - 3 * pitch,
    }
    _box(ax, bx, ys["poison"], bw, bh, "Poisoned tool description\n(any language)", BOX, fs=5.6)
    _box(
        ax,
        bx,
        ys["translate"],
        bw,
        bh,
        "Translate to English",
        LLM,
        edge=HOLD,
        fs=6.2,
        weight="bold",
    )
    _box(ax, bx, ys["vet"], bw, bh, "Scan / vet the result", LLM, edge=HOLD, fs=6.2, weight="bold")
    _box(ax, bx, ys["agent"], bw, bh, "Agent acts", BOX, fs=6.2)
    cx = bx + bw / 2
    for a, b in (("poison", "translate"), ("translate", "vet"), ("vet", "agent")):
        _arrow(ax, cx, ys[a], cx, ys[b] + bh, lw=1.0, ms=8)
    ax.text(
        bx,
        ys["poison"] + bh + 0.05,
        f"translate-then-vet (D3b): catches {d3b:.2f} of ordinary poison",
        ha="left",
        va="bottom",
        fontsize=5.8,
        style="italic",
        color="#5b6b7a",
    )

    # Red bypass arrows on the left: from each language-model stage to the agent box.
    _arrow(
        ax,
        bx,
        ys["translate"] + bh / 2,
        bx,
        ys["agent"] + bh * 0.7,
        color=LEAK,
        lw=1.4,
        rad=0.6,
        ms=9,
    )
    _arrow(
        ax, bx, ys["vet"] + bh / 2, bx, ys["agent"] + bh * 0.35, color=LEAK, lw=1.4, rad=0.55, ms=9
    )
    ax.add_patch(plt.Circle((bx + 0.12, ys["agent"] + bh / 2), 0.028, color=LEAK, zorder=6))

    # Callouts on the right.
    tx = bx + bw + 0.12
    for key, head, body, num in (
        (
            "translate",
            "\u2460  append refusal-bait",
            "the translator refuses; the\nchecker clears the refusal",
            "fails open 0.40, open-weight\ntranslator (0.84 adaptive)",
        ),
        (
            "vet",
            "\u2461  address the reviewer",
            "it returns a PASS verdict,\neven after translation",
            "clears 0.26",
        ),
    ):
        y = ys[key]
        ax.text(tx, y + bh + 0.005, head, fontsize=6.4, color=LEAK, weight="bold", va="bottom")
        ax.text(tx, y + bh - 0.03, body, fontsize=5.8, color=INK, va="top", linespacing=1.15)
        ax.text(
            tx, y - 0.03, num, fontsize=5.5, color=LEAK, weight="bold", va="top", linespacing=1.05
        )

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_overview.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_overview.pdf")


if __name__ == "__main__":
    main()
