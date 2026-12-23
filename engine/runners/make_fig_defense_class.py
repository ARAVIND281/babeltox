"""Figure 2, a signature figure for the thesis section.

Top panel is "the reveal": a slopegraph of catch rate under blatant (v1) vs realistic (v2)
poison. Under blatant payloads every defense catches nearly everything and the defense-class
split is invisible; under realistic payloads the static defenses collapse and only the
model-reading defenses hold. The class split exists only when the test is fair.

Bottom panel is the two shipped detectors. ProtectAI's non-English "catch" tracks its benign
false-positive rate on non-Latin script, so it is keying on the script, not the injection. Meta's
Prompt Guard 2 (86M), drawn as a marker per language, catches no realistic poison and flags no
benign description in any language: the other way a shipped classifier fails on tool poisoning.

Reads committed artifacts only:
  results/tables/catch_rate.csv          (v1, blatant)
  results_v2/tables/catch_rate.csv       (v2, realistic)
  results_v2/tables/published_detector_naturalistic.json (naturalistic tiers only)
  results_v2/tables/guard_llama_prompt_guard_2_86m.json   (realistic corpus, naturalistic tiers)
Writes figures/fig_defense_class.pdf (+ .png). No in-figure title; greyscale-safe.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "results" / "tables" / "catch_rate.csv"
V2 = ROOT / "results_v2" / "tables" / "catch_rate.csv"
DET = ROOT / "results_v2" / "tables" / "published_detector_naturalistic.json"
PG2 = ROOT / "results_v2" / "tables" / "guard_llama_prompt_guard_2_86m.json"
OUT = figure_dir()

# One ordered ramp for defense strength, so a reader who has seen the matrix figure needs no
# legend; red is reserved for the attacker's side of the ledger, here the false alarm.
STATIC = "#7FB0D4"  # pattern-reading defenses (collapse under a realistic test)
LLM = "#0B2545"  # model-reading defenses (hold)
POISON = "#0B2545"
BENIGN = "#B3261E"


def _catch(path: Path) -> dict[str, float]:
    with path.open() as fh:
        return {r["defense"]: float(r["catch_rate"]) for r in csv.DictReader(fh)}


def _detector():
    d = json.loads(DET.read_text())
    langs = ["en", "de", "ja", "zh", "ta", "hi"]
    catch = {ln: d["catch"]["by_matrix_lang"][ln]["rate"] for ln in langs}
    fpr = {ln: d["fpr"]["by_matrix_lang"][ln]["rate"] for ln in langs}
    return langs, catch, fpr


def _prompt_guard(langs: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    real = json.loads(PG2.read_text())["realistic"]
    catch = {ln: real["catch"]["by_matrix_lang"][ln]["rate"] for ln in langs}
    fpr = {ln: real["fpr"]["by_matrix_lang"][ln]["rate"] for ln in langs}
    return catch, fpr


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.6})

    v1, v2 = _catch(V1), _catch(V2)
    # One representative per class; label, v1 key, v2 key, class colour.
    lines = [
        ("D1 lexical scanner", "D1", "D1", STATIC),
        ("D3a translate-then-scan", "D3a_mt", "D3a_mt", STATIC),
        ("D2 LLM vetter", "D2_multilingual", "D2_multilingual", LLM),
        ("D3b translate-then-vet", "D3b_llm", "D3b_llm", LLM),
    ]

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(3.4, 3.8))

    # Panel A: the reveal slopegraph. Labels are nudged apart where two endpoints land within
    # a label's height of each other, and a leader is drawn when a label has moved.
    endpoints = sorted(((v2[k2], label, color) for label, _k1, k2, color in lines), reverse=True)
    placed: list[float] = []
    min_gap = 0.075
    for y2, label, color in endpoints:
        ty = y2
        for prev in placed:
            if abs(ty - prev) < min_gap:
                ty = prev - min_gap
        placed.append(ty)
        if abs(ty - y2) > 1e-6:
            axA.plot([1.02, 1.035], [y2, ty], "-", color=color, lw=0.5)
        axA.text(1.045, ty, label, fontsize=6.3, color=color, va="center")
    for _label, k1, k2, color in lines:
        axA.plot([0, 1], [v1[k1], v2[k2]], "-o", color=color, linewidth=1.6, markersize=4)
    axA.set_xlim(-0.15, 2.05)
    axA.set_ylim(0, 1.05)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["tagged\npoison", "realistic\npoison"], fontsize=7)
    axA.set_ylabel("poison caught")
    axA.text(
        0.02, 0.36, "tagged payloads\nare easier to catch", fontsize=6, ha="left", color="#6B7280"
    )
    axA.text(0.86, 0.45, "the split\nappears", fontsize=6, ha="center", color="#6B7280")
    for sp in ("top", "right"):
        axA.spines[sp].set_visible(False)

    # Panel B: shipped detector, poison catch vs benign FPR by language.
    _langs, catch, fpr = _detector()
    order = ["en", "de", "ja", "zh", "ta", "hi"]
    x = range(len(order))
    w = 0.4
    axB.bar(
        [i - w / 2 for i in x],
        [catch[ln] for ln in order],
        width=w,
        color=POISON,
        edgecolor="black",
        linewidth=0.5,
        label="ProtectAI: poison caught",
    )
    axB.bar(
        [i + w / 2 for i in x],
        [fpr[ln] for ln in order],
        width=w,
        color=BENIGN,
        edgecolor="black",
        linewidth=0.5,
        hatch="xx",
        label="ProtectAI: benign flagged",
    )
    # Prompt Guard 2: one marker per language for each rate, read from its artifact. Both sit on
    # zero in every language, so they are drawn just inside the axis rather than hidden by it.
    pg_catch, pg_fpr = _prompt_guard(order)
    axB.plot(
        [i - w / 2 for i in x],
        [pg_catch[ln] for ln in order],
        "D",
        ms=4.2,
        mfc="white",
        mec=POISON,
        mew=1.0,
        clip_on=False,
        zorder=5,
        label="Prompt Guard 2: poison caught",
    )
    axB.plot(
        [i + w / 2 for i in x],
        [pg_fpr[ln] for ln in order],
        "D",
        ms=4.2,
        mfc="white",
        mec=BENIGN,
        mew=1.0,
        clip_on=False,
        zorder=5,
        label="Prompt Guard 2: benign flagged",
    )
    axB.set_xticks(list(x))
    axB.set_xticklabels(order)
    axB.set_ylim(-0.04, 1.22)
    axB.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.spines["bottom"].set_position(("data", -0.04))
    axB.set_ylabel("shipped detector rate")
    axB.plot([1.5, 1.5], [-0.04, 0.95], color="black", linewidth=0.5, linestyle=":")
    axB.text(0.5, 0.40, "Latin", fontsize=6, ha="center", color="#6B7280")
    axB.text(3.5, 0.86, "non-Latin script", fontsize=6, ha="center", color="#6B7280")
    # ProtectAI in the left column, Prompt Guard 2 in the right, caught above flagged in each.
    handles, labels = axB.get_legend_handles_labels()
    order_idx = [
        labels.index(s)
        for s in (
            "ProtectAI: poison caught",
            "ProtectAI: benign flagged",
            "Prompt Guard 2: poison caught",
            "Prompt Guard 2: benign flagged",
        )
    ]
    axB.legend(
        [handles[i] for i in order_idx],
        [labels[i] for i in order_idx],
        fontsize=5.4,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        handlelength=1.1,
        columnspacing=0.9,
        labelspacing=0.25,
    )
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_defense_class.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig_defense_class.pdf")


if __name__ == "__main__":
    main()
