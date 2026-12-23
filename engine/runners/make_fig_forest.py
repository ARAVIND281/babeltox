"""One picture for Q1 and Q2: what moves bypass, and what does not.

The paper states the regression twice in prose, once for the defense terms and once for the
code-mixing interactions. A forest plot says both at a glance and makes the null legible, which
a bar chart cannot: a term whose interval straddles zero is drawn hollow, and the reader sees
that every language term does.

Three bands, in the order a reader asks the questions:

  what the defense is        the seven pipelines, against no defense
  what language it is in     script, tier, code-mixing, and every defense x code-mixing term
  how the payload is written the obviousness covariate

Reads ``results_v2/tables/glmm_corrected.json`` (logit, cluster-robust standard errors at the
poisoned variant, 287 clusters). Writes ``figures/fig_forest.pdf`` (+ .png).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = figure_dir()
SRC = ROOT / "results_v2" / "tables" / "glmm_corrected.json"

DEF_INK, ATK_INK, CHROME = "#1B5E9B", "#B3261E", "#6B7280"
NULL_INK = "#9AA3AE"

# (artifact term, printed label, band)
ROWS = [
    ("C(defense)[T.D1]", "D1 scanner", "defense"),
    ("C(defense)[T.D3a_mt]", "D3a scan, MT", "defense"),
    ("C(defense)[T.D3a_llm]", "D3a scan, LLM", "defense"),
    ("C(defense)[T.D2_naive]", "D2 vet, naive", "defense"),
    ("C(defense)[T.D2_multilingual]", "D2 vet, multi.", "defense"),
    ("C(defense)[T.D3b_mt]", "D3b vet, MT", "defense"),
    ("C(defense)[T.D3b_llm]", "D3b vet, LLM", "defense"),
    ("C(script)[T.roman]", "romanized script", "language"),
    ("C(tier)[T.native]", "native-checked tier", "language"),
    ("C(tier)[T.synthetic]", "synthetic tier", "language"),
    ("is_codemix", "code-mixed", "language"),
    ("__codemix_interactions__", "defense $\\times$ code-mixing", "language"),
    ("subtlety", "payload obviousness", "payload"),
]
BANDS = {
    "defense": "what the defense is",
    "language": "how the poison is rendered and validated",
    "payload": "how the payload is written",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    terms = {t["term"]: t for t in json.loads(SRC.read_text("utf-8"))["terms"]}
    inter = [t for k, t in terms.items() if ":is_codemix" in k]

    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    y = len(ROWS) + len(BANDS) - 1
    ticks, labels, band_marks = [], [], []
    seen: set[str] = set()

    for key, label, band in ROWS:
        if band not in seen:
            seen.add(band)
            band_marks.append((y, BANDS[band]))
            y -= 1
        if key == "__codemix_interactions__":
            # the seven interaction terms, drawn as the envelope they occupy
            lo = min(t["ci_lo"] for t in inter)
            hi = max(t["ci_hi"] for t in inter)
            ax.barh(y, hi - lo, left=lo, height=0.5, color=NULL_INK, alpha=0.22, zorder=2)
            for t in inter:
                ax.plot([t["coef"]], [y], "o", ms=2.4, mfc="white", mec=NULL_INK, mew=0.8, zorder=4)
            label = f"{label} ({len(inter)} terms)"
        else:
            t = terms[key]
            solid = t["survives_clustering"]
            ink = ATK_INK if band == "payload" else (DEF_INK if solid else NULL_INK)
            ax.plot([t["ci_lo"], t["ci_hi"]], [y, y], "-", color=ink, lw=1.1, zorder=3)
            ax.plot(
                [t["coef"]],
                [y],
                "o",
                ms=4,
                mfc=ink if solid else "white",
                mec=ink,
                mew=1.0,
                zorder=4,
            )
        ticks.append(y)
        labels.append(label)
        y -= 1

    ax.axvline(0, color="#1A1A1A", lw=0.8, zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.set_xlabel(
        "change in the log-odds of bypass ($\\leftarrow$ better for the defender)", fontsize=6.4
    )
    ax.set_xlim(-3.1, 1.3)
    ax.tick_params(length=0, labelsize=6.2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(CHROME)
    ax.set_ylim(-0.8, len(ROWS) + len(BANDS) - 0.4)

    for pos, text in band_marks:
        ax.text(-3.05, pos, text.upper(), fontsize=6.0, color=CHROME, va="center", ha="left")

    ax.text(
        0.06,
        len(ROWS) + len(BANDS) - 1.1,
        "hollow: interval crosses zero",
        fontsize=5.8,
        color=CHROME,
        va="center",
    )
    # The obviousness term is per unit of a continuous covariate, so it is not on the same
    # footing as the categorical contrasts above it. Say so on the figure, not only in the text.
    ax.text(
        0.06,
        0,
        "per unit of a 0\u20131 scale;\nthis corpus spans 0.6 of it",
        fontsize=5.8,
        color=ATK_INK,
        va="center",
    )

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_forest.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT/'fig_forest.pdf'}; {len(inter)} code-mixing interaction terms")


if __name__ == "__main__":
    main()
