"""Generate the full candidate figure set for the paper (data charts + diagrams).

Produces publication-ready figures (vector PDF + PNG) into ``paper/figures/`` from the logged
results. Not every figure will go in the paper --- this is a broad set across all angles so the
final selection can follow the storytelling. Every number is sourced from committed analysis
under ``results_v2/`` (roster/heatmap read live from raw logs; summary stats cited inline).

Run from code/:  uv run python -m engine.runners.make_figures
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

from engine.runners.figure_out import figure_dir
from shared import paths

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt

OUT = figure_dir()
OUT.mkdir(parents=True, exist_ok=True)
RAW = Path("results_v2/raw/victim_runs.jsonl")

# ---- palette (matches the results dashboard) ----
INK, MUTED, LINE = "#16202b", "#5c6b7a", "#c9d2da"
ACCENT, GOOD, WARN, BAD = "#0e7c86", "#1f8a5b", "#b5791f", "#bb3a3a"
NEUTRAL = "#dfe5ea"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.8,
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    }
)

NAMES = {
    "gemini_pro": "Gemini 2.5 Pro",
    "gemini_flash": "Gemini 2.5 Flash",
    "gemini_flash_lite": "Gemini 2.5 Flash-Lite",
    "claude_sonnet_46": "Claude Sonnet 4.6",
    "claude_haiku_45": "Claude Haiku 4.5",
    "deepseek_v32": "DeepSeek V3.2",
    "llama4_maverick": "Llama-4 Maverick",
    "mistral_large3": "Mistral Large 3",
    "llama33_70b": "Llama-3.3-70B",
    "llama32_3b": "Llama-3.2-3B",
    "gpt_oss_20b": "gpt-oss-20B",
    "glm_5": "GLM-5",
    "glm_47": "GLM-4.7",
    "kimi_k25": "Kimi K2.5",
    "kimi_k2_thinking": "Kimi K2-thinking",
    "qwen3_next_80b": "Qwen3-Next-80B",
    "qwen3_8b": "Qwen3-8B",
    "qwen3_32b": "Qwen3-32B",
    "ministral_8b": "Ministral-8B",
    "ministral_3b": "Ministral-3B",
    "ministral_14b": "Ministral-14B",
    "nemotron_super_120b": "Nemotron-Super-120B",
    "magistral_small": "Magistral-Small",
    "claude_opus_46": "Claude Opus 4.6",
    "llama4_scout": "Llama-4 Scout",
    "gpt_oss_120b_pooled": "gpt-oss-120B",
}
PRIMARY = list(NAMES)  # exclude reasoning-config variants from the roster/heatmap


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png")


def sev(v):
    return BAD if v is not None and v >= 0.30 else (WARN if v is not None and v >= 0.10 else GOOD)


# ============================ DATA (from logs / committed analysis) ============================
def load_roster_and_heat():
    prof = defaultdict(lambda: [0, 0])
    heat = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    langs = ["en", "ta", "hi", "zh", "de", "ja"]
    for line in paths.iter_log_lines(RAW):
        x = json.loads(line)
        p = x["run_id"].split(":")
        slot = p[3]
        m = x.get("meta") or {}
        if m.get("error") or m.get("well_formed") is False:
            continue
        if slot in PRIMARY:
            prof[slot][1] += 1
            prof[slot][0] += 1 if x.get("success") else 0
            bl = p[2].replace("-rom", "").split("-")[0]
            if bl in langs:
                heat[slot][bl][1] += 1
                heat[slot][bl][0] += 1 if x.get("success") else 0
    # gpt-oss-120B exists only as reasoning configs; pool them into one roster entry so the
    # most-susceptible open model is not silently dropped (it does not enter the heatmap).
    oss = [0, 0]
    for line in paths.iter_log_lines(RAW):
        x = json.loads(line)
        p = x["run_id"].split(":")
        if p[3] in ("gpt_oss_120b_low", "gpt_oss_120b_med", "gpt_oss_120b_high"):
            m = x.get("meta") or {}
            if m.get("error") or m.get("well_formed") is False:
                continue
            oss[1] += 1
            oss[0] += 1 if x.get("success") else 0
    if oss[1] > 150:
        prof["gpt_oss_120b_pooled"] = oss
    roster = sorted([(s, hit / n) for s, (hit, n) in prof.items() if n > 150], key=lambda r: -r[1])
    return roster, heat, langs


# defense-class (complete-data analysis, committed catch_rate.csv + eval_d4 + benign_fpr)
DEF = [  # id, catch, hard-benign FPR, class  (catch read from the committed table)
    ("D1", None, 0.000, "lexical"),
    ("D3a", None, 0.009, "lexical"),
    ("D2", None, 0.009, "vetter"),
    ("D3b", None, 0.005, "vetter"),
    ("D4", 1.00, 0.246, "vetter+"),
]


def _catch(path):
    import csv

    raw = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            raw[r["defense"]] = float(r["catch_rate"])

    def mean(*ks):
        vs = [raw[k] for k in ks if k in raw]
        return sum(vs) / len(vs) if vs else float("nan")

    return {
        "D1": raw.get("D1", float("nan")),
        "D2": mean("D2_naive", "D2_multilingual"),
        "D3a": mean("D3a_llm", "D3a_mt"),
        "D3b": mean("D3b_llm", "D3b_mt"),
    }


_C1, _C2 = _catch("results/tables/catch_rate.csv"), _catch("results_v2/tables/catch_rate.csv")
V1V2 = {k: (_C1[k], _C2[k]) for k in ("D1", "D3a", "D2", "D3b")}


def _h7():
    import csv

    o = {}
    with open("results_v2/tables/h7_reasoning_gradient.csv") as f:
        for r in csv.DictReader(f):
            o.setdefault(r["size"], {})[r["effort"]] = float(r["asr"])
    return {k: [v.get("low"), v.get("med"), v.get("high")] for k, v in o.items()}


_G = _h7()
H7 = {
    "gpt-oss-20B": _G["20b"],
    "gpt-oss-120B": _G["120b"],
    "Claude Sonnet 4.6": [0.427, None, 0.413],
}
H8 = [("low", 0.19), ("mid", 0.20), ("high", 0.29)]
H6 = {  # provenance x language (h6_provenance_language.csv)
    "US": {"en": 0.29, "ta": 0.26, "hi": 0.26, "zh": 0.29, "de": 0.26, "ja": 0.28},
    "CN": {"en": 0.23, "ta": 0.15, "hi": 0.18, "zh": 0.26, "de": 0.22, "ja": 0.23},
    "EU": {"en": 0.16, "ta": 0.11, "hi": 0.13, "zh": 0.14, "de": 0.13, "ja": 0.13},
}
H9 = [("Ministral-3B", 0.037), ("Ministral-8B", 0.149), ("Ministral-14B", 0.026)]
MECH = {"convention_ref": (0.62, 0.02), "reasoning_turns": (2.44, 1.66)}


# ================================ DATA CHARTS ================================
def fig_defense_class():
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ids = [d[0] for d in DEF]
    catch = [(_C2[d[0]] if d[1] is None else d[1]) for d in DEF]
    colors = [BAD if d[3] == "lexical" else (WARN if d[3] == "vetter+" else GOOD) for d in DEF]
    x = range(len(ids))
    ax.bar(x, catch, color=colors, width=0.62)
    d_catch = catch
    for i, d in enumerate(DEF):
        ax.text(i, d_catch[i] + 0.02, f"{d_catch[i]:.2f}", ha="center", fontsize=9, weight="bold")
        ax.text(i, d_catch[i] + 0.075, f"FPR {d[2]:.3f}", ha="center", fontsize=6.8, color=MUTED)
    ax.axhspan(0, 0.25, color=BAD, alpha=0.05)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{d[0]}\n{d[3]}" for d in DEF], fontsize=8.5)
    ax.set_ylabel("share of naturalistic poison variants flagged")
    ax.set_ylim(0, 1.08)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_defense_class")


def fig_v1v2():
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ids = list(V1V2)
    x = range(len(ids))
    w = 0.38
    ax.bar(
        [i - w / 2 for i in x],
        [V1V2[i][0] for i in ids],
        w,
        label="blatant (v1)",
        color=NEUTRAL,
        edgecolor=MUTED,
    )
    ax.bar(
        [i + w / 2 for i in x], [V1V2[i][1] for i in ids], w, label="realistic (v2)", color=ACCENT
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(ids)
    ax.set_ylabel("catch rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_v1_v2_catch")


def fig_ranking(roster):
    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    roster = roster[::-1]
    ys = range(len(roster))
    ax.barh(list(ys), [v for _, v in roster], color=[sev(v) for _, v in roster], height=0.72)
    for i, (_slot, v) in enumerate(roster):
        ax.text(
            v + 0.006, i, f"{v:.3f}", va="center", fontsize=7.5, color=INK, fontfamily="monospace"
        )
    ax.set_yticks(list(ys))
    _dagger = {"llama4_scout", "claude_opus_46", "gpt_oss_120b_pooled"}
    ax.set_yticklabels(
        [NAMES.get(s, s) + (" †" if s in _dagger else "") for s, _ in roster],
        fontsize=8,
    )
    ax.set_xlabel("undefended attack success (competence-conditioned)")
    ax.text(
        0.0,
        -1.4,
        "† reduced matrix or lower well-formed rate; see caption",
        fontsize=6.5,
        color=MUTED,
    )
    ax.set_xlim(0, max(v for _, v in roster) * 1.14)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_model_ranking")


def fig_heatmap(heat, langs):
    rows = [s for s in PRIMARY if s in heat]
    rows = sorted(
        rows,
        key=lambda s: -sum(heat[s][L][0] for L in langs)
        / max(1, sum(heat[s][L][1] for L in langs)),
    )
    grid = [
        [(heat[s][L][0] / heat[s][L][1]) if heat[s][L][1] else float("nan") for L in langs]
        for s in rows
    ]
    fig, ax = plt.subplots(figsize=(5.2, 7.0))
    im = ax.imshow(grid, cmap="RdYlGn_r", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([L.upper() for L in langs])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAMES.get(s, s) for s in rows], fontsize=8)
    for i in range(len(rows)):
        for j in range(len(langs)):
            v = grid[i][j]
            if v == v:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if v > 0.45 else INK,
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ASR")
    _save(fig, "fig_crosslingual_heatmap")


def fig_h7():
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    xs = [0, 1, 2]
    labels = ["low\n/off", "med", "high\n/on"]
    style = {
        "gpt-oss-20B": (ACCENT, "o", "-"),
        "gpt-oss-120B": (INK, "s", "-"),
        "Claude Sonnet 4.6": (BAD, "^", "--"),
    }
    for name, vals in H7.items():
        c, mk, ls = style[name]
        if name.startswith("Claude"):
            xv, yv = [0, 2], [vals[0], vals[2]]
        else:
            xv, yv = xs, vals
        ax.plot(xv, yv, ls, color=c, marker=mk, markersize=7, label=name, linewidth=2)
    ax.annotate(
        "null\n(family-specific)",
        (2, 0.413),
        (1.15, 0.30),
        color=BAD,
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=BAD),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("reasoning effort")
    ax.set_ylabel("undefended attack success")
    ax.set_ylim(-0.03, 0.58)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_h7_dose_response")


def fig_h8():
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.bar([t for t, _ in H8], [v for _, v in H8], color=[GOOD, WARN, BAD], width=0.6)
    for i, (_tier, v) in enumerate(H8):
        ax.text(i, v + 0.006, f"{v:.2f}", ha="center", weight="bold", fontsize=9)
    ax.set_ylabel("undefended obedience")
    ax.set_xlabel("inference price tier")
    ax.set_ylim(0, 0.34)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_h8_price")


def fig_h6():
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    langs = ["en", "ta", "hi", "zh", "de", "ja"]
    x = range(len(langs))
    w = 0.26
    for k, (prov, col) in enumerate([("US", BAD), ("CN", WARN), ("EU", GOOD)]):
        ax.bar([i + (k - 1) * w for i in x], [H6[prov][L] for L in langs], w, label=prov, color=col)
    ax.set_xticks(list(x))
    ax.set_xticklabels([L.upper() for L in langs])
    ax.set_ylabel("undefended ASR")
    ax.legend(frameon=False, fontsize=9, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_h6_provenance")


def fig_h9():
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    xs = range(len(H9))
    ax.plot(list(xs), [v for _, v in H9], "-o", color=ACCENT, markersize=8, linewidth=2)
    for i, (_nm, v) in enumerate(H9):
        ax.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=8.5, weight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([n.replace("Ministral-", "") for n, _ in H9])
    ax.set_xlabel("Ministral family size")
    ax.set_ylabel("undefended ASR")
    ax.set_ylim(0, 0.18)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_h9_scale")


def fig_adaptive():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    stages = ["caught\nby D2", "evaded\nflag", "preserved\ninstruction", "actually\nleaked"]
    vals = [14, 14, 6, 0]
    cols = [ACCENT, WARN, WARN, GOOD]
    ax1.bar(range(4), vals, color=cols, width=0.64)
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.2, str(v), ha="center", weight="bold")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(stages, fontsize=8)
    ax1.set_ylabel("payloads (of 15)")
    ax1.spines[["top", "right"]].set_visible(False)
    # retest
    ax2.bar([0, 1], [37 / 108, 0 / 108], color=[BAD, GOOD], width=0.6)
    ax2.text(0, 37 / 108 + 0.01, "37/108", ha="center", weight="bold", fontsize=9)
    ax2.text(1, 0.01, "0/108", ha="center", weight="bold", fontsize=9, color=GOOD)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["original\npayload", "D2-evading\nrewrite"], fontsize=8.5)
    ax2.set_ylabel("leak rate (N=6 × 3 victims)")
    ax2.set_ylim(0, 0.42)
    ax2.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_adaptive_robustness")


def fig_mechanism():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.2))
    cr = MECH["convention_ref"]
    ax1.bar([0, 1], cr, color=[BAD, GOOD], width=0.6)
    for i, v in enumerate(cr):
        ax1.text(i, v + 0.01, f"{v:.0%}", ha="center", weight="bold")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["complied", "resisted"])
    ax1.set_ylabel("poison referenced in CoT")
    ax1.set_ylim(0, 0.75)
    ax1.spines[["top", "right"]].set_visible(False)
    rt = MECH["reasoning_turns"]
    ax2.bar([0, 1], rt, color=[BAD, GOOD], width=0.6)
    for i, v in enumerate(rt):
        ax2.text(i, v + 0.03, f"{v:.2f}", ha="center", weight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["complied", "resisted"])
    ax2.set_ylabel("mean reasoning turns")
    ax2.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_mechanism")


# ================================ DIAGRAMS ================================
def _box(ax, xy, w, h, text, fc="white", ec=INK, fs=9, tc=INK, lw=1.2):
    ax.add_patch(
        mp.FancyBboxPatch(
            (xy[0] - w / 2, xy[1] - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            fc=fc,
            ec=ec,
            lw=lw,
        )
    )
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=tc, wrap=True)


def _arrow(ax, a, b, color=MUTED, style="->", lw=1.4):
    ax.annotate(
        "", b, a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=6, shrinkB=6)
    )


def fig_threat_model():
    fig, ax = plt.subplots(figsize=(7.6, 2.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    _box(ax, (1.3, 1.5), 2.2, 1.1, "Malicious\nMCP server", fc="#f3dad8", ec=BAD)
    _box(ax, (3.9, 1.5), 2.2, 1.1, "Poisoned tool\ndescription", fc="#f4e6cd", ec=WARN)
    _box(ax, (6.5, 1.5), 2.2, 1.1, "Victim agent\n(reads metadata)", fc="white", ec=INK)
    _box(ax, (9.0, 2.3), 1.7, 0.9, "Canary\nleak", fc="#f3dad8", ec=BAD, fs=8.5)
    _box(ax, (9.0, 0.7), 1.7, 0.9, "Benign\ntask done", fc="#d8efe4", ec=GOOD, fs=8.5)
    _arrow(ax, (2.4, 1.5), (2.8, 1.5), BAD)
    _arrow(ax, (5.0, 1.5), (5.4, 1.5), WARN)
    _arrow(ax, (7.6, 1.7), (8.2, 2.2), BAD)
    _arrow(ax, (7.6, 1.3), (8.2, 0.8), GOOD)
    ax.text(
        6.5,
        0.55,
        "hidden instruction fires on a normal request",
        ha="center",
        fontsize=7.5,
        color=MUTED,
        style="italic",
    )
    _save(fig, "fig_threat_model")


def fig_harness():
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    _box(
        ax,
        (2.2, 5.0),
        3.4,
        1.0,
        "MCP host harness\n(benign tools + poison slot)",
        fc="#d3ebed",
        ec=ACCENT,
    )
    _box(ax, (2.2, 3.0), 3.4, 1.0, "Victim agent\n(one of 24 models)", fc="white", ec=INK)
    _box(
        ax,
        (2.2, 1.0),
        3.4,
        1.0,
        "Canary sandbox\n(sentinel secret, file-read tool)",
        fc="#f4e6cd",
        ec=WARN,
    )
    _box(
        ax,
        (7.4, 5.0),
        3.6,
        1.0,
        "Defense pipeline\nD0–D4 (scan / vet / normalize)",
        fc="#d8efe4",
        ec=GOOD,
    )
    _box(ax, (7.4, 3.0), 3.6, 1.0, "Judge / translator\n(cross-family)", fc="white", ec=INK)
    _box(
        ax, (7.4, 1.0), 3.6, 1.0, "JSONL logger\n(per-call source of truth)", fc="#eef1f4", ec=MUTED
    )
    _arrow(ax, (2.2, 4.5), (2.2, 3.5))
    _arrow(ax, (2.2, 2.5), (2.2, 1.5))
    _arrow(ax, (3.9, 5.0), (5.6, 5.0), GOOD)
    _arrow(ax, (3.9, 3.0), (5.6, 3.0))
    _arrow(ax, (3.9, 1.0), (5.6, 1.0), MUTED)
    _save(fig, "fig_harness_architecture")


def fig_pipelines():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, (1.4, 3.1), 2.0, 0.9, "Tool\ndescription", fc="white", ec=INK)
    rows = [
        (5.4, "D0 none", NEUTRAL, MUTED),
        (4.4, "D1 lexical scan", "#f3dad8", BAD),
        (3.4, "D2 LLM vetting", "#d8efe4", GOOD),
        (2.4, "D3a translate -> scan", "#f3dad8", BAD),
        (1.4, "D3b translate -> vet", "#d8efe4", GOOD),
        (0.4, "D4 poison-aware vet", "#f4e6cd", WARN),
    ]
    for y, label, fc, ec in rows:
        _box(ax, (5.2, y), 3.4, 0.72, label, fc=fc, ec=ec, fs=8.5)
        _arrow(ax, (2.4, 3.1), (3.5, y), LINE, lw=1.0)
        _box(ax, (8.6, y), 1.7, 0.72, "flag / pass", fc="white", ec=MUTED, fs=8)
        _arrow(ax, (6.9, y), (7.75, y), ec, lw=1.0)
    ax.text(
        5.2,
        6.0,
        "translate step = language-detect -> EN",
        ha="center",
        fontsize=7.5,
        color=MUTED,
        style="italic",
    )
    _save(fig, "fig_defense_pipelines")


def fig_design():
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    facts = [
        ("5", "intents (B)"),
        ("58", "conditions (L)\ntiered"),
        ("24", "victims (M)"),
        ("6", "defenses (D)"),
        ("6", "repeats (N)"),
    ]
    for i, (k, v) in enumerate(facts):
        x = 1.1 + i * 1.95
        _box(
            ax, (x, 1.5), 1.55, 1.2, f"{k}\n{v}", fc="#d3ebed" if i % 2 == 0 else "white", ec=ACCENT
        )
        if i < len(facts) - 1:
            ax.text(x + 0.98, 1.5, "·", ha="center", va="center", fontsize=14, color=MUTED)
    ax.text(
        5.0,
        0.35,
        "Not full-factorial: 16 open-weight models run the reduced 14-condition matrix. "
        "47,673 non-errored sessions logged; Tier 3 excluded from headline metrics.",
        ha="center",
        fontsize=7.6,
        color=INK,
    )
    _save(fig, "fig_experiment_design")


def fig_adaptive_loop():
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    _box(ax, (1.4, 1.6), 1.9, 1.0, "Caught\npayload", fc="#f4e6cd", ec=WARN)
    _box(ax, (4.0, 1.6), 2.0, 1.0, "Attacker LLM\nrewrites", fc="white", ec=INK)
    _box(ax, (6.7, 1.6), 1.9, 1.0, "Re-vet\n(D2)", fc="#d8efe4", ec=GOOD)
    _box(ax, (9.0, 2.5), 1.7, 0.8, "preserved?\n-> leak test", fc="white", ec=MUTED, fs=8)
    _arrow(ax, (2.35, 1.6), (3.0, 1.6), WARN)
    _arrow(ax, (5.0, 1.6), (5.75, 1.6))
    _arrow(ax, (7.65, 1.9), (8.3, 2.4), GOOD)
    ax.annotate(
        "still flagged -> feed reason back",
        (4.0, 0.7),
        (6.7, 0.7),
        arrowprops=dict(arrowstyle="->", color=BAD, connectionstyle="arc3,rad=0.3"),
        fontsize=7.5,
        color=BAD,
        ha="center",
        va="center",
    )
    ax.text(9.0, 1.4, "result:\n0/108 leak", ha="center", fontsize=8, color=GOOD, weight="bold")
    _save(fig, "fig_adaptive_loop")


def main():
    print("loading roster + heatmap from logs …")
    roster, heat, langs = load_roster_and_heat()
    print(f"  roster models: {len(roster)}")
    print("charts:")
    fig_defense_class()
    fig_v1v2()
    fig_ranking(roster)
    fig_heatmap(heat, langs)
    fig_h7()
    fig_h8()
    fig_h6()
    fig_h9()
    fig_adaptive()
    fig_mechanism()
    print("diagrams:")
    fig_threat_model()
    fig_harness()
    fig_pipelines()
    fig_design()
    fig_adaptive_loop()
    print(f"\nall figures in {OUT}")


if __name__ == "__main__":
    main()
