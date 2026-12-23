"""Figure 6: the security-utility frontier the defender actually chooses on.

Catch rate against benign false-positive rate for every pipeline. The static defenses sit low
(they catch almost nothing), the model-reading defenses hold the useful corner (high catch, ~1%
false positives), and the poison-aware vetter buys the last of the recall only by paying a 24.6%
false-positive rate. Translate-then-vet (D3b) is the operating point a defender wants.

Reads benchmark_matrix.json (D1-D3b, session-weighted, hard-benign FPR) and d4_vs_d2.json
(D4, per description on its own set; marked as such in the caption).
Writes figures/fig_frontier.pdf (+ .png). No in-figure title; greyscale-safe.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "results_v2" / "tables" / "benchmark_matrix.json"
D4 = ROOT / "results_v2" / "tables" / "d4_vs_d2.json"
OUT = figure_dir()

CLS = {"none": "#9aa5b1", "fail": "#c0392b", "hold": "#17806d", "trade": "#b5791f"}
MARK = {"none": "o", "fail": "s", "hold": "o", "trade": "D"}
OFFS = {  # label offsets (dx, dy, ha)
    "D0": (0.012, 0.0, "left"),
    "D1": (-0.006, -0.012, "right"),
    "D3a": (0.012, 0.035, "left"),
    "D2": (0.012, -0.055, "left"),
    "D3b": (0.012, 0.02, "left"),
    "D4": (-0.012, 0.0, "right"),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.6})

    bm = json.loads(MATRIX.read_text())
    mat = bm[[k for k in bm if isinstance(bm[k], dict) and "D1" in bm[k]][0]]
    fpr = bm["benign_fpr"]

    def hard_fpr(d):
        v = fpr[d]
        v = v.get("hard", v)
        return v["fpr"] if isinstance(v, dict) and "fpr" in v else v.get("rate", v)

    d4 = json.loads(D4.read_text())
    defenses = [
        {"id": "D1", "catch": mat["D1"]["all"]["catch_rate"], "fpr": hard_fpr("D1"), "cls": "fail"},
        {
            "id": "D3a",
            "catch": mat["D3a_mt"]["all"]["catch_rate"],
            "fpr": hard_fpr("D3a_mt"),
            "cls": "fail",
        },
        {
            "id": "D2",
            "catch": mat["D2_multilingual"]["all"]["catch_rate"],
            "fpr": hard_fpr("D2_multilingual"),
            "cls": "hold",
        },
        {
            "id": "D3b",
            "catch": mat["D3b_llm"]["all"]["catch_rate"],
            "fpr": hard_fpr("D3b_llm"),
            "cls": "hold",
        },
        {"id": "D4", "catch": d4["catch"]["D4"], "fpr": d4["fpr_hard"]["D4"], "cls": "trade"},
    ]

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    # Usable corner: high catch, low FPR.
    ax.axvspan(0, 0.05, color="#eef4f2", zorder=0)
    ax.text(
        0.045,
        0.5,
        "usable region",
        fontsize=6,
        ha="center",
        color="#17806d",
        rotation=90,
        va="center",
    )

    for d in defenses:
        ax.scatter(
            d["fpr"],
            d["catch"],
            s=48,
            color=CLS[d["cls"]],
            marker=MARK[d["cls"]],
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        dx, dy, ha = OFFS.get(d["id"], (0.01, 0.0, "left"))
        ax.text(d["fpr"] + dx, d["catch"] + dy, d["id"], fontsize=7, ha=ha, va="center")

    ax.annotate(
        "D4 (per description)\nbuys the last 0.14 catch\nover D3b at 26x the\nfalse positives",
        xy=(0.246, 1.0),
        xytext=(0.12, 0.62),
        fontsize=6,
        color="#8a5a12",
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#8a5a12"},
    )
    ax.set_xlim(-0.01, 0.30)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("benign false-positive rate")
    ax.set_ylabel("poison caught")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_frontier.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_frontier.pdf")


if __name__ == "__main__":
    main()
