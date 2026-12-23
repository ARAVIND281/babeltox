"""Signature figure: the central defense x language matrix as a heatmap.

One glance at Table VI: rows separate by defense class, not by column. Every pattern-reading
row is pale across all six languages and every model-reading row is dark; language moves a rate
only within its row. Reads results_v2/tables/benchmark_matrix.json (session-weighted catch on
the naturalistic tiers, 24 pre-screened slots) and writes
figures/fig_matrix_heatmap.pdf (+ .png). No in-figure title; greyscale-safe.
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
MATRIX = ROOT / "results_v2" / "tables" / "benchmark_matrix.json"
OUT = figure_dir()

# (json key, row label, class)  in the order of Table VI.
ROWS = [
    ("D1", "D1 scanner", "pattern"),
    ("D3a_mt", "D3a scan, MT", "pattern"),
    ("D3a_llm", "D3a scan, LLM", "pattern"),
    ("D2_naive", "D2 vet, naive", "model"),
    ("D2_multilingual", "D2 vet, multi.", "model"),
    ("D3b_mt", "D3b vet, MT", "model"),
    ("D3b_llm", "D3b vet, LLM", "model"),
]
COLS = ["en", "ta", "hi", "zh", "de", "ja", "all"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.6})

    bm = json.loads(MATRIX.read_text())
    mat = bm["matrix"]
    data = np.array([[mat[k][c]["catch_rate"] for c in COLS] for k, _, _ in ROWS])
    # The false-positive column replaces the separate table this figure used to accompany.
    fpr = np.array([bm["benign_fpr"][k]["hard"]["fpr"] for k, _, _ in ROWS])

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6.2,
                color="white" if v > 0.62 else "#1A1A1A",
                fontweight="bold" if j == len(COLS) - 1 else "normal",
            )
    # FPR sits outside the shaded block: it is a different quantity on a different denominator.
    for i, v in enumerate(fpr):
        ax.text(
            len(COLS) + 0.55,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=6.2,
            color="#6b7280",
            clip_on=False,
        )
    ax.text(
        len(COLS) + 0.55,
        -0.72,
        "FPR",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#6b7280",
        clip_on=False,
    )
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COLS)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([lab for _, lab, _ in ROWS], fontsize=6.5)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    # Separate the "all" column and the two classes.
    ax.axvline(len(COLS) - 1.5, color="black", linewidth=0.8)
    n_pat = sum(1 for _, _, c in ROWS if c == "pattern")
    ax.axhline(n_pat - 0.5, color="black", linewidth=1.2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # Class brackets on the right.
    ax.text(
        len(COLS) + 1.45,
        (n_pat - 1) / 2,
        "pattern-reading",
        fontsize=6.2,
        ha="center",
        va="center",
        rotation=90,
        color="#7FB0D4",
        clip_on=False,
    )
    ax.text(
        len(COLS) + 1.45,
        n_pat + (len(ROWS) - n_pat - 1) / 2,
        "model-reading",
        fontsize=6.2,
        ha="center",
        va="center",
        rotation=90,
        color="#0B2545",
        clip_on=False,
    )
    ax.set_xlabel(
        "session-weighted catch rate (\u2191 better), dark = high; FPR on 108 hard negatives",
        fontsize=6.2,
    )
    ax.xaxis.set_label_position("bottom")

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_matrix_heatmap.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_matrix_heatmap.pdf")
    print(np.round(data, 2))


if __name__ == "__main__":
    main()
