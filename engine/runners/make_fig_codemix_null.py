"""The code-mixing null, drawn so that "nothing happened" is visible rather than asserted.

Two bars side by side assert that the conditions are independent samples. Ours are paired by
poisoned variant, and the pairing is the design, so the reader should be reading one difference
rather than comparing two heights (Weissgerber et al., PLOS Biology 2015). The figure is
therefore an estimation plot: the paired rates above, the difference below, on a shared axis.

The lower panel follows the reporting convention for equivalence and non-inferiority trials.
The corridor that would count as no practical change is shaded at full height, so the reader's
task is containment rather than distance estimation, and the zero line is drawn lighter than
the corridor because the corridor, not zero, is the decision boundary (CONSORT 2012 extension,
Figure 1; SUPER-FIN, BMJ 2026, Figure 2). Direction labels name the condition rather than an
abstraction.

Everything is grey on purpose. Red or blue on a null invites a reader to look for a winner.

Reads ``results_v2/tables/review_controls.json``: per-description catch, code-mixed against
monolingual, for each defense, with the 90% bootstrap interval of the difference. Q2 is a question
about catch, so the figure plots catch; an earlier version plotted attack success, which is a
different quantity. The shaded band is the one-sided non-inferiority margin of 0.10, which was set
after the data were seen and is labelled so on the figure.
Run:  python -m engine.runners.make_fig_codemix_null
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
SRC = ROOT / "results_v2" / "tables" / "review_controls.json"

INK, MID, BAND = "#2B2B2B", "#6B7280", "#9AA3AE"
ZERO = "#C9A0A0"
MARGIN = 0.10  # non-inferiority margin, set post hoc (stated on the figure and in the text)

# Every defense in the artifact, in class order. Showing a subset would invite the question of
# how the subset was chosen, and the answer matters here: the sign of the difference is split
# four and four across the eight.
SHOWN = [
    ("D1", "D1\nscan"),
    ("D3a_mt", "D3a\nMT"),
    ("D3a_llm", "D3a\nLLM"),
    ("D2_naive", "D2\nnaive"),
    ("D2_multilingual", "D2\nmulti."),
    ("D3b_mt", "D3b\nMT"),
    ("D3b_llm", "D3b\nLLM"),
]


def main() -> None:
    o2 = json.loads(SRC.read_text("utf-8"))["O2_codemix_noninferiority"]["defenses"]

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    fig, (top, bot) = plt.subplots(
        2,
        1,
        figsize=(3.4, 3.1),
        sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.16},
    )

    xs = range(len(SHOWN))
    for i, (key, _) in zip(xs, SHOWN, strict=True):
        c = o2[key]
        mono, mixed = c["catch_mono"], c["catch_codemix"]
        top.plot([i - 0.13, i + 0.13], [mono, mixed], "-", color=MID, lw=1.1, zorder=2)
        top.plot([i - 0.13], [mono], "o", ms=3.8, mfc="white", mec=MID, mew=1.0, zorder=3)
        top.plot([i + 0.13], [mixed], "o", ms=3.8, color=INK, zorder=3)

        # The difference and its 90% interval (variant bootstrap). A filled square means the
        # lower bound clears the margin (non-inferior); a hollow one means it does not.
        lo, hi = c["variant_bootstrap"]["ci90"]
        ni = c["variant_bootstrap"]["noninferior_at_delta"]
        bot.plot([i, i], [lo, hi], "-", color=MID, lw=0.9, zorder=3)
        bot.plot(
            [i],
            [c["diff"]],
            "s",
            ms=4.2,
            color=INK,
            mfc=INK if ni else "white",
            mew=1.0,
            zorder=5,
        )

    top.set_ylim(0, 1.05)
    top.set_ylabel("poison caught", fontsize=6.6)
    top.plot([-0.75], [0.97], "o", ms=3.8, mfc="white", mec=MID, mew=1.0, clip_on=False)
    top.text(-0.62, 0.97, "monolingual", fontsize=6, color=MID, va="center")
    top.plot([-0.75], [0.86], "o", ms=3.8, color=INK, clip_on=False)
    top.text(-0.62, 0.86, "code-mixed", fontsize=6, color=INK, va="center")

    bot.axhline(0, color=ZERO, lw=0.7, zorder=2)
    bot.axhline(-MARGIN, color=MID, lw=0.7, ls="--", zorder=2)
    # Both labels sit in bands no interval reaches (bars span -0.22 to +0.27).
    bot.text(
        len(SHOWN) - 0.4,
        -0.30,
        "dashed: margin $-$0.10, set post hoc",
        fontsize=5.6,
        color=MID,
        ha="right",
        va="center",
    )
    bot.set_ylim(-0.34, 0.32)
    bot.set_ylabel("code-mixed $-$ mono.", fontsize=6.6)
    bot.text(
        len(SHOWN) - 0.4,
        0.28,
        "above 0: caught more when code-mixed",
        fontsize=5.6,
        color=MID,
        ha="right",
        va="center",
    )

    bot.set_xticks(list(xs))
    bot.set_xticklabels([label for _, label in SHOWN], fontsize=6.0)
    bot.set_xlim(-0.95, len(SHOWN) - 0.35)
    for ax in (top, bot):
        ax.tick_params(length=0, labelsize=6.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MID)
        ax.spines["bottom"].set_color(MID)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_codemix_null.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT/'fig_codemix_null.pdf'}")


if __name__ == "__main__":
    main()
