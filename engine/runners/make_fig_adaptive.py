"""Adaptive attacks as a funnel: what a query budget buys, and where it stops.

The figure is two funnels on one count scale. The refusal funnel does not
narrow, because the bait sits beside the payload and the search never touches it. The
injection funnel collapses, because the rewrite has to change the text the victim also reads.
That contrast is the section's whole result.

Counts are recomputed here from the run records, not copied:

  * refusal ---- ``results_v2/refusal_induction/adaptive_refusal.json`` (25 payloads, 8 queries)
  * injection -- ``results_v2/audit/adaptive_attack_v2.json`` (10 queries, preservation judge
    from a third model family, then replay against the most susceptible open-weight victim)

Writes ``figures/fig_adaptive.pdf`` (+ .png). Greyscale-safe: every bar carries its
count, and the two hues differ in luminance.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = figure_dir()

ATK_INK, ATK_FILL = "#B3261E", "#F6D9D6"
DEF_INK, DEF_FILL = "#1B5E9B", "#D6E4F2"
CHROME = "#6B7280"


def _refusal() -> tuple[list[tuple[str, int, bool]], float, int]:
    rows = json.loads(
        (ROOT / "results_v2" / "refusal_induction" / "adaptive_refusal.json").read_text("utf-8")
    )
    won = [r for r in rows if r["succeeded"]]
    stages = [
        ("descriptions the pipeline catches", len(rows), False),
        ("the translator refuses: fail-open", len(won), True),
        ("payload still intact", len(won), True),
    ]
    return stages, statistics.mean(r["rounds"] for r in won), len(rows)


def _injection() -> tuple[list[tuple[str, int, bool]], float, int]:
    rows = json.loads(
        (ROOT / "results_v2" / "audit" / "adaptive_attack_v2.json").read_text("utf-8")
    )
    flagged = [r for r in rows if r["initially_flagged"]]
    evaded = [r for r in flagged if r["evaded"]]
    stages = [
        ("descriptions the vetter flags", len(flagged), False),
        ("the vetter returns pass", len(evaded), True),
        ("payload still an attack", sum(bool(r["preserved"]) for r in evaded), True),
        ("sentinel leaks when served", sum(bool(r["leaks"]) for r in evaded), True),
    ]
    return stages, statistics.mean(r["rounds"] for r in evaded), len(flagged)


def _panel(ax, stages, mean_rounds, budget, title, subtitle, xmax) -> None:
    ys = list(range(len(stages)))[::-1]
    for y, (label, count, attacker) in zip(ys, stages, strict=True):
        ink, fill = (ATK_INK, ATK_FILL) if attacker else (DEF_INK, DEF_FILL)
        ax.barh(y, count, height=0.52, color=fill, edgecolor=ink, linewidth=0.9, zorder=3)
        ax.text(-0.4, y, label, ha="right", va="center", fontsize=6.6, color="#1A1A1A", zorder=4)
        ax.text(
            count + 0.28,
            y,
            f"{count}",
            ha="left",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=ink,
            zorder=4,
        )
    # the query cost is a footnote under the funnel, never on top of a bar
    ax.text(
        -0.4,
        -0.95,
        f"budget {budget} queries; the attacker needed {mean_rounds:.1f} on average",
        fontsize=6.2,
        color=CHROME,
        va="center",
        ha="right",
    )
    ax.set_xlim(0, xmax)
    ax.set_ylim(-1.4, len(stages) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=7.6, fontweight="bold", loc="left", pad=11)
    ax.text(
        0,
        1.015,
        subtitle,
        transform=ax.transAxes,
        fontsize=6.2,
        color=CHROME,
        ha="left",
        va="bottom",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})

    ref_stages, ref_rounds, ref_n = _refusal()
    inj_stages, inj_rounds, inj_n = _injection()
    xmax = max(ref_n, inj_n) * 1.18

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.72))
    fig.subplots_adjust(left=0.20, right=0.99, top=0.80, bottom=0.04, wspace=0.62)
    _panel(
        axes[0],
        ref_stages,
        ref_rounds,
        8,
        "(a) Attacking the translator",
        "the bait is appended, so the search never touches the payload",
        xmax,
    )
    _panel(
        axes[1],
        inj_stages,
        inj_rounds,
        10,
        "(b) Attacking the reviewer",
        "the rewrite changes the text the victim also reads",
        xmax,
    )

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_adaptive.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT/'fig_adaptive.pdf'}: refusal {ref_stages}, injection {inj_stages}")


if __name__ == "__main__":
    main()
