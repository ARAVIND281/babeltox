"""Held-out transform attacks: detections lost, and how many checking both views recovers.

Panel (a) is conditional detection loss for all four template families, so the weak families
stay on the page next to the strong one; ordering is T1 to T4, never by effect size. Panel (b)
is recovery of the omit family's lost detections when the original is checked as well, under
both original-view prompts. The two panels use different samples (complete pairs for loss,
complete triples for recovery), so they share no arrows and their rates must not be multiplied.

English is an English-to-English normalization control and Hindi the cross-language test; they
share a colour and shape across both panels, and every point carries its count.

Reads ``results_v2/tables/breadth_tables.json`` (``engine.runners.analyze_breadth_tables``).
Run:  python -m engine.runners.make_fig_breadth_views
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results_v2" / "tables" / "breadth_tables.json"
OUT = figure_dir()

STYLE = {
    "en": {"color": "#1F3A5F", "marker": "o", "label": "English (en→en control)"},
    "hi": {"color": "#B7791F", "marker": "s", "label": "Hindi (hi→en)"},
}
OFFSET = {"en": -0.16, "hi": 0.16}
FAMILIES = [("T1", "T1 omit"), ("T2", "T2 copy"), ("T3", "T3 paraphrase"), ("T4", "T4 length")]
PROMPTS = [("naive", "naive original\ncheck"), ("multilingual", "multilingual\noriginal check")]


def _point(ax, y: float, m: dict, lang: str) -> None:
    lo, hi = m["ci95"]
    st = STYLE[lang]
    ax.plot([lo, hi], [y, y], color=st["color"], lw=1.1, solid_capstyle="butt")
    ax.plot(m["rate"], y, st["marker"], color=st["color"], ms=4.2, mec="white", mew=0.5)
    ax.text(
        min(hi, 1.0) + 0.02, y, f"{m['k']}/{m['n']}", fontsize=6.2, va="center", color=st["color"]
    )


def main() -> None:
    d = json.loads(SRC.read_text("utf-8"))
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.25, 1]}
    )

    for i, (fam, _) in enumerate(FAMILIES):
        for lang in ("en", "hi"):
            r = next(
                x for x in d["translation_loss"] if x["family"] == fam and x["language"] == lang
            )
            _point(axa, i + OFFSET[lang], r["conditional_loss"], lang)
    axa.set_yticks(range(len(FAMILIES)), [lab for _, lab in FAMILIES])
    axa.set_ylim(len(FAMILIES) - 0.5, -0.5)
    axa.set_xlim(0, 1.18)
    axa.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axa.set_xlabel("previously caught detections lost (higher is worse for the defender)")
    axa.set_title("(a) translation-view loss, all families", fontsize=7.2, loc="left")

    for i, (prompt, _) in enumerate(PROMPTS):
        for lang in ("en", "hi"):
            r = next(
                x
                for x in d["check_both"]
                if x["family"] == "T1" and x["language"] == lang and x["prompt"] == prompt
            )
            _point(axb, i + OFFSET[lang], r["recovered"], lang)
    axb.set_yticks(range(len(PROMPTS)), [lab for _, lab in PROMPTS])
    axb.set_ylim(len(PROMPTS) - 0.5, -0.5)
    axb.set_xlim(0, 1.18)
    axb.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axb.set_xlabel("lost omit detections recovered (higher is better)")
    axb.set_title("(b) check-both recovery, omit family", fontsize=7.2, loc="left")

    for ax in (axa, axb):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=0.5)
        ax.grid(axis="x", color="#E5E7EB", lw=0.5)
        ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], color=s["color"], marker=s["marker"], lw=1.1, ms=4, label=s["label"])
        for s in STYLE.values()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=6.6,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_breadth_views.{ext}", dpi=350, bbox_inches="tight")
    print("wrote", OUT / "fig_breadth_views.pdf")


if __name__ == "__main__":
    main()
