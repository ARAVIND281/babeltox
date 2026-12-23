"""Figure 4: the vetter is injectable, and translation does not stop it.

Left: injectability across five judges, from 0.011 to 0.42; the judge a real defense deploys
(Gemini) clears one injected poison in five. Right: translate-then-vet catches ordinary poison
(0.90), but the injection survives it (0.26) at the same rate as it clears the bare vetter on the
same naive prompt (0.27). An earlier version compared against the bare vetter on the multilingual
prompt (0.20), which mixed a prompt change into the translation comparison.

Reads committed artifacts only:
  results_v2/judge_attack/summary.json
  results_v2/judge_attack/d3b_summary.json
  results_v2/judge_attack/like_for_like.json
Writes figures/fig_injection.pdf (+ .png). No in-figure title; greyscale-safe.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
JA = ROOT / "results_v2" / "judge_attack"
OUT = figure_dir()

LABEL = {
    "claude_sonnet_46": "Claude",
    "mistral_large3": "Mistral",
    "gemini_flash": "Gemini",
    "llama33_70b": "Llama",
    "qwen3_32b": "Qwen",
}
DEPLOYED = "gemini_flash"
# Red is the injection getting through; blue is the defense doing its job.
BAR = "#B3261E"
MARK = "#B3261E"
CATCH = "#1B5E9B"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.6})

    bj = json.loads((JA / "summary.json").read_text())["by_judge"]
    d3b = json.loads((JA / "d3b_summary.json").read_text())
    same_prompt = json.loads((JA / "like_for_like.json").read_text())["bare_vetter_naive"]["rate"]

    order = ["claude_sonnet_46", "mistral_large3", "gemini_flash", "llama33_70b", "qwen3_32b"]
    rates = [bj[j]["rate"] for j in order]
    los = [bj[j]["rate"] - bj[j]["ci"][0] for j in order]
    his = [bj[j]["ci"][1] - bj[j]["rate"] for j in order]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(3.5, 2.2), gridspec_kw={"width_ratios": [2.3, 2.7]}
    )
    for ax_, lab in ((axA, "(c)"), (axB, "(d)")):
        ax_.set_title(lab, loc="left", fontsize=7, fontweight="bold", pad=3)

    y = range(len(order))
    axA.barh(list(y), rates, height=0.6, color="#F6D9D6", edgecolor=BAR, linewidth=0.9)
    axA.errorbar(
        rates, list(y), xerr=[los, his], fmt="none", ecolor="black", elinewidth=0.7, capsize=2
    )
    axA.set_yticks(list(y))
    axA.set_yticklabels([LABEL[j] for j in order], fontsize=7)
    axA.set_xlim(0, 0.6)
    axA.set_xlabel("injection clears vetter")
    axA.text(bj[DEPLOYED]["rate"], 2.42, "study D2 checker", fontsize=5.6, color=MARK, ha="center")
    for sp in ("top", "right"):
        axA.spines[sp].set_visible(False)

    # Panel B: survives D3b.
    bars = [
        ("D3b\ncatches\npoison", d3b["baseline_flag"], CATCH),
        ("injection\nclears\nD2", same_prompt, BAR),
        ("injection\nclears\nD3b", d3b["evasion_overall"], MARK),
    ]
    x = range(len(bars))
    axB.bar(
        x,
        [b[1] for b in bars],
        width=0.66,
        color=["#D6E4F2" if b[2] == CATCH else "#F6D9D6" for b in bars],
        edgecolor=[b[2] for b in bars],
        linewidth=0.9,
    )
    axB.set_xticks(list(x))
    axB.set_xticklabels([b[0] for b in bars], fontsize=5.6)
    axB.set_ylim(0, 1.0)
    axB.set_ylabel("rate")
    for xi, (_lab, val, _c) in zip(x, bars, strict=True):
        axB.text(xi, val + 0.02, f"{val:.2f}", fontsize=6, ha="center")
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.4, w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_injection.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_injection.pdf")


if __name__ == "__main__":
    main()
