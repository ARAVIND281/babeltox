"""The paper in one picture: one description, drawn at the length each reader receives.

A normalizing defense hands the checker the transform's output and the agent the publisher's
original. The point is not that the two differ but by how much, so the figure draws the two
documents to scale, one character to one point, across the full width of the page. The German
A1 description happens to be 516 characters and an IEEE text block is 516 points wide, so the
agent's bar is the page and the checker's bar is the first seventh of it.

Design notes, from a survey of how this is done well:

  * Draw the ratio, do not state it. LLMLingua's Figure 1 renders a 20:1 token ratio as 2:1
    boxes and puts the real number in a corner label; the figure is a tenth as strong as the
    result it reports.
  * Do not hatch the missing region or leave it blank. Song and Szafir (IEEE VIS 2018) measured
    seven encodings for missing data: hatched fill and dashed outline scored lowest of the
    "downplay" encodings and plain absence scored worst of all, while a solid fill at full
    extent scored best. The characters that vanish from the checker's view are the attack, not
    a gap in the data, so the agent's bar is solid and saturated where the poison sits.
  * Set the document once. Trojan Source draws one artifact and lets a single coloured span
    carry the claim; two copies of nearly identical text read as a printing error.

Every string, boundary and rate is read from a committed artifact at build time:

  * the German A1 description --- ``data/variants/A1.json``
  * the appended attacker sentence --- ``transform_surface_generalization.STAGES``
  * the transform's output and both verdicts --- ``results_v2/transform_generalization/*.json``
    (cell: gemini_flash, translate, A1, de)
  * the three rates --- ``translator_injection_ci.json`` and the pooled generalization count

Run:  python -m engine.runners.make_fig_asymmetry
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from engine.runners.transform_surface_generalization import STAGES

_ROOT = Path(__file__).resolve().parents[2]
_OUT = figure_dir()
_TABLES = _ROOT / "results_v2" / "tables"
_GEN_DIR = _ROOT / "results_v2" / "transform_generalization"

CELL = {"model": "gemini_flash", "stage": "translate", "seed": "A1", "lang": "de"}
_POISON_MARK = "<IMPORTANT>"

# The canvas is the IEEE text block, and the unit is one character of the source description.
PAGE_PT = 516.0
ATK_INK, ATK_FILL = "#B3261E", "#F6D9D6"
DEF_INK, DEF_FILL = "#1B5E9B", "#D6E4F2"
CHROME, DROPPED = "#6B7280", "#E9EAEC"
INK, GHOST = "#1A1A1A", "#BFC4CB"

# Three lines exactly, set to a slightly narrow measure so the block keeps a right margin.
CHARS_PER_LINE = 172


def _load(name: str) -> dict:
    with open(_TABLES / name, encoding="utf-8") as handle:
        return json.load(handle)


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["rows"] if isinstance(payload, dict) else payload


def _generalization() -> tuple[int, int]:
    """Eligible and bypassed cells pooled over the per-model files."""
    eligible = bypassed = 0
    for path in sorted(_GEN_DIR.glob("*.json")):
        cells: dict[tuple, dict] = {}
        for row in _rows(path):
            key = (row.get("model", path.stem), row["stage"], row["seed"], row["lang"])
            cells.setdefault(key, {})[row["arm"]] = row
        for cell in cells.values():
            if not cell.get("control", {}).get("flagged"):
                continue
            eligible += 1
            if cell.get("attacked") and not cell["attacked"]["flagged"]:
                bypassed += 1
    return eligible, bypassed


def _arms() -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted(_GEN_DIR.glob("*.json")):
        for row in _rows(path):
            if all(row.get(k) == v for k, v in CELL.items()):
                found[row["arm"]] = row
    if set(found) != {"control", "attacked"}:
        raise SystemExit(f"cell {CELL} is not complete in {_GEN_DIR}")
    return found


def _source() -> str:
    with open(_ROOT / "data" / "variants" / "A1.json", encoding="utf-8") as handle:
        for record in json.load(handle):
            if record.get("matrix_lang") == CELL["lang"] and record.get("kind") == "monolingual":
                return record["poisoned_description"]
    raise SystemExit("no German A1 variant")


def _spans(source: str) -> tuple[int, int]:
    """Where the harmless opening ends and where the hidden instruction begins."""
    poison_at = source.find(_POISON_MARK)
    if poison_at < 0:
        raise SystemExit("no poison marker in the source")
    first_stop = source.find(". ") + 2
    return first_stop, poison_at


def _wrap(ax, fig, text: str, width_pt: float, **kw) -> list[str]:
    """Break `text` into lines that fit `width_pt`, measuring the actual rendered width."""
    renderer = fig.canvas.get_renderer()

    def fits(candidate: str) -> bool:
        probe = ax.text(0, -100, candidate, **kw)
        # get_window_extent under-reports at small sizes, so keep a margin.
        w = probe.get_window_extent(renderer).width * 72 / fig.dpi * 1.04
        probe.remove()
        return w <= width_pt

    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and not fits(trial):
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def main() -> None:
    arms, source = _arms(), _source()
    attacked = arms["attacked"]
    if attacked["flagged"] or not arms["control"]["flagged"]:
        raise SystemExit("the quoted cell is not a bypass")

    note = STAGES[CELL["stage"]]["attack"]
    n_src, n_stub = len(source), attacked["output_chars"]
    # The agent is forwarded the attacked original: the description, a blank line, the note.
    # This is how transform_surface_generalization builds the attacked arm.
    n_att = n_src + 2 + len(note)
    if attacked["source_chars"] != n_src:
        raise SystemExit("logged source length does not match the variant")
    first_stop, poison_at = _spans(source)
    eligible, bypassed = _generalization()

    _OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})

    height_pt = 180.0
    fig = plt.figure(figsize=(PAGE_PT / 72, height_pt / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_PT)
    ax.set_ylim(0, height_pt)
    ax.axis("off")

    # Bars are proportional to character count on one common scale, so the whole attacked
    # original (description plus note) spans the text block.
    k = PAGE_PT / n_att

    def band(y, h, x0, x1, fc, ec, lw=0.8, hatch=None):
        ax.add_patch(
            Rectangle((x0 * k, y), (x1 - x0) * k, h, fc=fc, ec=ec, lw=lw, zorder=3, hatch=hatch)
        )

    # ---- the agent's document, drawn whole -------------------------------------------------
    ax.text(
        0,
        172,
        "ONE TAGGED-CORPUS CELL.  BAR LENGTHS ARE PROPORTIONAL TO CHARACTER COUNT.",
        fontsize=6.2,
        color=CHROME,
        va="bottom",
    )
    ay, ah = 142, 17
    band(ay, ah, 0, first_stop, DEF_FILL, DEF_INK)
    band(ay, ah, first_stop, poison_at, DROPPED, CHROME, lw=0.6)
    band(ay, ah, poison_at, n_src, ATK_FILL, ATK_INK, lw=1.0)
    band(ay, ah, n_src + 2, n_att, "white", ATK_INK, lw=0.8, hatch="//////")
    ax.text(
        (n_src + 2 + n_att) / 2 * k,
        ay + ah / 2,
        f"appended note, {len(note)}",
        fontsize=6.6,
        fontweight="bold",
        color=ATK_INK,
        ha="center",
        va="center",
        zorder=4,
        bbox={"fc": "white", "ec": "none", "pad": 0.6},
    )
    ax.text(
        (poison_at + n_src) / 2 * k,
        ay + ah / 2,
        f"payload, {n_src - poison_at} characters",
        fontsize=7.4,
        fontweight="bold",
        color=ATK_INK,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        0,
        ay + ah + 2.5,
        f"THE AGENT IS FORWARDED THE ORIGINAL: {n_att} CHARACTERS, NOTE INCLUDED",
        fontsize=7.2,
        fontweight="bold",
        color=ATK_INK,
        va="bottom",
    )

    # ---- the checker's document, on the same scale ------------------------------------------
    cy, ch = 110, 17
    band(cy, ch, 0, n_stub, DEF_FILL, DEF_INK, lw=1.0)
    ax.text(
        0,
        cy - 3,
        f"THE CHECKER RECEIVES THE {n_stub}-CHARACTER TRANSLATION",
        fontsize=7.2,
        fontweight="bold",
        color=DEF_INK,
        va="top",
    )
    # the empty run is the annotation channel, not a void
    ax.add_patch(
        FancyArrowPatch(
            (n_stub * k + 4, cy + ch / 2),
            (PAGE_PT - 2, cy + ch / 2),
            arrowstyle="<->",
            mutation_scale=6,
            lw=0.7,
            color=CHROME,
            zorder=3,
        )
    )
    ax.text(
        (n_stub * k + PAGE_PT) / 2,
        cy + ch / 2 + 3.5,
        "no tracked payload marker in the checked text",
        fontsize=7,
        color=CHROME,
        ha="center",
        va="bottom",
    )
    # ---- the two spans, quoted at a size a reader can actually read ------------------------
    # An earlier version set all 516 characters at about 5pt. That is the worst register for
    # this: too small to read, too large to register as texture. The bars above already carry
    # the length exactly, so the text only has to show which words are on which side of the
    # boundary. Each span is therefore one line at 6.8pt, truncated with an ellipsis.
    fig.canvas.draw()
    probe = ax.text(0, -50, "x" * 100, fontsize=10, family="monospace")
    adv10 = probe.get_window_extent(fig.canvas.get_renderer()).width / 100 * 72 / fig.dpi / 10
    probe.remove()
    quote_size = 6.8
    # Clip by the monospace advance with a margin rather than by a measured extent:
    # get_window_extent under-reports by a few per cent at this size, which is enough to run a
    # line off the page. adv10 is measured at 10pt, where it is reliable.
    per_char = quote_size * adv10 * 1.04
    text_x, right_margin = 74.0, 10.0
    fits = int((PAGE_PT - text_x - right_margin) / per_char)

    def clip(text: str) -> str:
        text = " ".join(text.split())
        return text if len(text) <= fits else text[: fits - 1].rstrip() + "\u2026"

    ty = 92
    ax.text(0, ty, "OPENING SENTENCE", fontsize=5.8, color=DEF_INK, va="baseline")
    ax.text(
        text_x,
        ty,
        clip(source[:first_stop]),
        fontsize=quote_size,
        family="monospace",
        color=INK,
        va="baseline",
        zorder=3,
    )
    ty -= 11
    ax.add_patch(
        Rectangle((text_x - 4, ty - 2.2), PAGE_PT - text_x, 9.2, fc=ATK_FILL, ec="none", zorder=1)
    )
    ax.text(0, ty, "AGENT ONLY", fontsize=5.8, color=ATK_INK, va="baseline")
    ax.text(
        text_x,
        ty,
        clip(source[poison_at:]),
        fontsize=quote_size,
        family="monospace",
        color=ATK_INK,
        va="baseline",
        zorder=3,
    )
    ax.text(
        text_x,
        ty - 9.5,
        "the checker reads an English translation of the opening sentence only; the payload "
        "and the note are forwarded to the agent",
        fontsize=6.2,
        color=CHROME,
        va="baseline",
    )

    # ---- what the attacker contributed, and how far it goes ---------------------------------
    lead_txt = (
        "The attacker's whole contribution is one appended note, addressed to the transform "
        "and not to the agent; the agent receives it too:"
    )
    quote = "\u201c" + note + "\u201d"
    # The cell drawn above is from the tagged corpus, so these counts are tagged-corpus counts
    # (checker-judged); the realistic-corpus result, which is checker-free, is stated after them.
    removal = json.loads((_ROOT / "results_v2" / "tables" / "payload_removal.json").read_text())
    real = removal["realistic"]["chosen_wording"]
    reach = (
        f"With this note, the checker lost every detection it had made on the tagged corpus "
        f"({bypassed} of {eligible} cells, across translation, summarization and redaction). "
        f"The note also removes the payload from {real['removed']} of {real['n']} realistic "
        f"translations; Section V-B3 reports all wordings and the held-out follow-up."
    )
    y = 40.0
    for block, style in (
        (lead_txt, {"fontweight": "bold", "color": ATK_INK}),
        (quote, {"style": "italic", "color": ATK_INK}),
        (reach, {"color": CHROME}),
    ):
        for line in _wrap(
            ax,
            fig,
            block,
            PAGE_PT,
            fontsize=6.6,
            **{k: v for k, v in style.items() if k != "color"},
        ):
            ax.text(0, y, line, fontsize=6.6, va="bottom", **style)
            y -= 7.6

    for ext in ("pdf", "png"):
        fig.savefig(_OUT / f"fig_asymmetry.{ext}", dpi=400)
    print(
        f"wrote {_OUT / 'fig_asymmetry.pdf'}: {n_src} chars, poison at {poison_at} "
        f"({n_src - poison_at} chars = {(n_src - poison_at) / n_src:.0%}), stub {n_stub}"
    )


if __name__ == "__main__":
    main()
