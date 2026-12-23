"""Figure 3: the translator-refusal fail-open.

Left: the induced fail-open by translator, with the adaptive attacker's reach marked. Safety
training runs the wrong way here: the weak open translator a cost-bound defender deploys fails
open most, the frontier translators least. Right: failing closed on a refusal removes the fail
-open at no benign cost.

Reads committed artifacts only:
  results_v2/refusal_induction/refusal_gradient.json
  results_v2/refusal_induction/mitigation.json
  results_v2/refusal_induction/mitigation_fpr.json
Writes figures/fig_refusal.pdf (+ .png). No in-figure title; greyscale-safe.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "results_v2" / "refusal_induction"
OUT = figure_dir()

ADAPTIVE = 21 / 25  # adaptive_refusal.json: 21/25 fail open
# Red is the attack succeeding; blue is the defense holding. Nothing else is coloured.
OPEN = "#B3261E"
FRONTIER = "#B3261E"
FIX = "#1B5E9B"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.6})

    grad = json.loads((DIR / "refusal_gradient.json").read_text())["by_translator"]
    mit = json.loads((DIR / "mitigation.json").read_text())["overall"]
    fpr_doc = json.loads((DIR / "mitigation_fpr.json").read_text())
    refused, n_benign = fpr_doc["refused"], fpr_doc["n"]

    order = ["gpt-oss (open)", "Claude Sonnet 4.6", "Gemini Flash"]
    rates = [grad[t]["rate"] for t in order]
    los = [grad[t]["rate"] - grad[t]["ci"][0] for t in order]
    his = [grad[t]["ci"][1] - grad[t]["rate"] for t in order]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(3.5, 2.2), gridspec_kw={"width_ratios": [2.6, 1.9]}
    )
    for ax_, lab in ((axA, "(a)"), (axB, "(b)")):
        ax_.set_title(lab, loc="left", fontsize=7, fontweight="bold", pad=3)

    x = range(len(order))
    axA.bar(x, rates, width=0.66, color="#F6D9D6", edgecolor=OPEN, linewidth=0.9)
    axA.errorbar(x, rates, yerr=[los, his], fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
    axA.axhline(ADAPTIVE, color=OPEN, linestyle="--", linewidth=0.9)
    axA.text(2.35, ADAPTIVE - 0.03, "adaptive\n0.84", fontsize=6, ha="right", color=OPEN, va="top")
    axA.set_xticks(list(x))
    axA.set_xticklabels(["gpt-oss\n(open-weight)", "Claude", "Gemini"], fontsize=6.2)
    axA.set_ylim(0, 1.0)
    axA.set_ylabel("poison fails open")
    for sp in ("top", "right"):
        axA.spines[sp].set_visible(False)

    # Panel B: the fix.
    axB.bar(
        [0], [mit["bypass_undefended"]], width=0.6, color="#F6D9D6", edgecolor=OPEN, linewidth=0.9
    )
    axB.bar(
        [1], [mit["bypass_failclosed"]], width=0.6, color="#D6E4F2", edgecolor=FIX, linewidth=0.9
    )
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["as built", "fail\nclosed"], fontsize=6.4)
    axB.set_ylim(0, 1.0)
    axB.set_ylabel("fail-open rate")
    axB.annotate(
        "",
        xy=(0.86, mit["bypass_failclosed"] + 0.21),
        xytext=(0.20, mit["bypass_undefended"] - 0.02),
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#6B7280"},
    )
    axB.text(0.52, 0.62, "\u221295%", fontsize=7.4, ha="center", fontweight="bold", color=FIX)
    axB.text(
        1,
        0.085,
        f"{refused}/{n_benign} benign\nflagged",
        fontsize=5.8,
        ha="center",
        color="#6B7280",
    )
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.4, w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_refusal.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_refusal.pdf")


if __name__ == "__main__":
    main()
