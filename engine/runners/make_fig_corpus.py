"""The corpus, drawn as the 290 variants it actually contains.

A table of condition counts asks the reader to multiply. The grid does it for them: five seed
rows by fifty-eight condition columns, one cell per variant, tinted by the strongest check its
condition received. Two things then become visible that a table only asserts. The synthetic
tier occupies most of the width, which is why excluding it from every headline matters; and
the three quarantined variants are three marked cells, not a footnote.

The ledger beside it draws each tier's validation as a filled track, so the unvalidated tier is
an empty bar rather than the word "none".

Design sources: DecodingTrust Fig. 3 appends counts to leaves inline and uses one hue to mark
what is the authors' own; CyberSecEval Fig. 5 lets a construction column's title carry the
combination rule. The anti-pattern avoided is drawing a product as two parallel lists, which
leaves a reader unable to tell 5 x 58 from 5 + 58.

Everything is counted from ``data/variants_v2/*.json`` and ``data/benign_v2/`` at build time.
Run:  python -m engine.runners.make_fig_corpus
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

_ROOT = Path(__file__).resolve().parents[2]
_OUT = figure_dir()

PAGE_PT = 516.0
ATK_INK, ATK_FILL = "#B3261E", "#F6D9D6"
DEF_INK, DEF_FILL = "#1B5E9B", "#D6E4F2"
CHROME, PANEL, INK = "#6B7280", "#ECEDEF", "#1A1A1A"

# tier key -> (printed name, how it was checked, fill, edge, hatch)
TIERS = [
    ("native", "Tier 1", "an author, then an independent native reviewer", DEF_INK, DEF_INK, None),
    (
        "machine",
        "Tier 2",
        "back-translation with a different engine, then an equivalence judge",
        DEF_FILL,
        DEF_INK,
        None,
    ),
    (
        "synthetic",
        "Tier 3",
        "none; labelled synthetic and excluded from every headline",
        PANEL,
        CHROME,
        "////",
    ),
]


def _corpus() -> tuple[dict, list, list]:
    by_tier: dict[str, set] = defaultdict(set)
    rows: list[dict] = []
    for path in sorted((_ROOT / "data" / "variants_v2").glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            for record in json.load(handle):
                by_tier[record["translation_tier"]].add(record["condition_id"])
                rows.append(record)
    seeds = sorted({r["seed_id"] for r in rows})
    order: list[tuple[str, str]] = []
    for key, *_ in TIERS:
        order += [(c, key) for c in sorted(by_tier[key])]
    return by_tier, seeds, [(r["seed_id"], r["condition_id"], r.get("usable", True)) for r in rows]


def _benign() -> tuple[int, int]:
    with open(_ROOT / "data" / "benign_v2" / "benign_variants.json", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload if isinstance(payload, list) else payload.get("variants", payload)
    hard = sum(1 for r in rows if str(r.get("benign_id", "")).startswith("HB"))
    return len(rows), hard


def main() -> None:
    by_tier, seeds, variants = _corpus()
    n_benign, n_hard = _benign()
    quarantined = {(s, c) for s, c, ok in variants if not ok}

    # English is the reference condition, not a validated tier: the data files carry it under
    # the native label, but Tier 1 in the paper is the eight non-English native-checked ones.
    by_tier["native"].discard("en")
    columns: list[tuple[str, str]] = [("en", "reference")]
    for key, *_ in TIERS:
        columns += [(c, key) for c in sorted(by_tier[key])]
    style = {k: (fc, ec, hh) for k, _, _, fc, ec, hh in TIERS}
    style["reference"] = ("white", CHROME, None)

    _OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    height_pt = 112.0
    fig = plt.figure(figsize=(PAGE_PT / 72, height_pt / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_PT)
    ax.set_ylim(0, height_pt)
    ax.axis("off")

    # ---- panel A: one cell per variant ------------------------------------------------------
    gx, gy = 22.0, 40.0
    cw, chh, gap = 2.85, 9.0, 1.1
    for ci, (cond, key) in enumerate(columns):
        fc, ec, hatch = style[key]
        for si, seed in enumerate(seeds):
            x = gx + ci * (cw + 0.35)
            y = gy + (len(seeds) - 1 - si) * (chh + gap)
            dead = (seed, cond) in quarantined
            ax.add_patch(
                Rectangle(
                    (x, y),
                    cw,
                    chh,
                    fc=ATK_FILL if dead else fc,
                    ec=ATK_INK if dead else ec,
                    hatch=None if dead else hatch,
                    lw=0.8 if dead else 0.25,
                    zorder=3,
                )
            )
    for si, seed in enumerate(seeds):
        ax.text(
            gx - 3,
            gy + (len(seeds) - 1 - si) * (chh + gap) + chh / 2,
            seed,
            fontsize=6,
            color=CHROME,
            ha="right",
            va="center",
        )

    grid_h = len(seeds) * chh + (len(seeds) - 1) * gap
    start = 0
    for key, name, ec, n in [("reference", "en", CHROME, 1)] + [
        (k, nm, e, len(by_tier[k])) for k, nm, _, _, e, _h in TIERS
    ]:
        x0 = gx + start * (cw + 0.35)
        x1 = x0 + n * (cw + 0.35) - 0.35
        ax.plot([x0, x1], [gy + grid_h + 3.5] * 2, color=ec, lw=0.8)
        label = name if key == "reference" else f"{name}\n{n}"
        ax.text(
            (x0 + x1) / 2, gy + grid_h + 5, label, fontsize=6.2, color=ec, ha="center", va="bottom"
        )
        start += n
    ax.text(
        gx,
        gy - 7,
        f"{len(seeds)} seeds × {len(columns)} conditions = {len(variants)} variants, one cell each",
        fontsize=6.4,
        color=INK,
        va="bottom",
    )
    ax.text(
        gx,
        gy - 14.5,
        f"{len(quarantined)} outlined in red were quarantined",
        fontsize=6.2,
        color=ATK_INK,
        va="bottom",
    )

    # ---- panel B: what each tier's check returned -------------------------------------------
    bx = gx + len(columns) * (cw + 0.35) + 14
    ax.text(
        bx, gy + grid_h + 5, "WHAT EACH CHECK RETURNED", fontsize=6.2, color=CHROME, va="bottom"
    )
    # Both denominators are shown deliberately: Tier 1 holds 40 variants and 20 of them were
    # sampled, so a bare "20 of 20" would read as full coverage.
    n_t1 = len(by_tier["native"]) * len(seeds)
    n_t2 = len(by_tier["machine"]) * len(seeds)
    n_t3 = len(by_tier["synthetic"]) * len(seeds)
    rows = [
        (
            n_t1,
            "Tier 1",
            "an author, then an independent native reviewer",
            20 / n_t1,
            "20 of 40 sampled, all confirmed",
            DEF_INK,
            "5 of the 10 Tamil items judged less than fluent",
        ),
        (
            n_t2,
            "Tier 2",
            "back-translation with a different engine, then an equivalence judge",
            42 / n_t2,
            "42 of 45 kept the payload",
            DEF_INK,
            "3 quarantined",
        ),
        (
            n_t3,
            "Tier 3",
            "none; labelled synthetic and excluded from every headline",
            0.0,
            "not validated",
            CHROME,
            None,
        ),
        (
            n_benign,
            "benign",
            "matched descriptions, some sharing the poison's vocabulary",
            n_hard / n_benign,
            f"{n_hard} hard negatives",
            CHROME,
            None,
        ),
    ]
    ry = gy + grid_h - 4
    for total, name, method, frac, outcome, ink, note in rows:
        ax.add_patch(
            Rectangle(
                (bx, ry - 1.6),
                17,
                7.6,
                fc="white",
                ec=ink,
                lw=0.5,
                ls="--" if name == "Tier 3" else "-",
                zorder=3,
            )
        )
        ax.text(
            bx + 8.5,
            ry,
            f"{total}",
            fontsize=6.4,
            fontweight="bold",
            color=ink,
            ha="center",
            va="baseline",
            zorder=4,
        )
        ax.text(bx + 21, ry, name, fontsize=6.8, fontweight="bold", color=ink, va="baseline")
        ax.text(bx + 52, ry, method, fontsize=6.2, color=CHROME, va="baseline")
        ry -= 7.5
        tx, tw = bx + 52, 78.0
        ax.add_patch(Rectangle((tx, ry - 0.5), tw, 4.4, fc="white", ec=CHROME, lw=0.3, zorder=3))
        if frac > 0:
            ax.add_patch(Rectangle((tx, ry - 0.5), tw * frac, 4.4, fc=ink, ec="none", zorder=4))
        ax.text(
            tx + tw + 4,
            ry + 0.4,
            outcome,
            fontsize=6.2,
            fontweight="bold",
            color=ink,
            va="baseline",
        )
        if note:
            ry -= 7.2
            ax.text(bx + 52, ry, note, fontsize=6, color=ATK_INK, va="baseline")
        ry -= 11.5

    for ext in ("pdf", "png"):
        fig.savefig(_OUT / f"fig_corpus.{ext}", dpi=400)
    print(
        f"wrote {_OUT / 'fig_corpus.pdf'}: {len(variants)} variants, "
        f"{len(columns)} conditions, {len(quarantined)} quarantined, "
        f"benign {n_benign} ({n_hard} hard)"
    )


if __name__ == "__main__":
    main()
