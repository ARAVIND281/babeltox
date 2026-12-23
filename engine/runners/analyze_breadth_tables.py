"""Paper tables for the prospective transform-attack follow-up. Offline: no model calls.

Reads the frozen follow-up analysis (``results_v2/breadth_followup_20260927/analysis.json``,
produced by ``engine.breadth.analyze``) and selects the rows the paper reports. It computes
nothing new: every count, rate and interval is copied from that file, so the analysis JSON
stays the numerical authority. The selection keeps all four template families and both
original-view prompts, including the unfavorable rows, and never pools the held-out cohort
with the existing-seed extension or with the earlier A1/A3 checker-views cohort.

Writes ``results_v2/tables/breadth_tables.{json,tex}``.

Run:  python -m engine.runners.analyze_breadth_tables
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results_v2" / "breadth_followup_20260927" / "analysis.json"
OUT = ROOT / "results_v2" / "tables" / "breadth_tables"

FAMILIES = ("T1", "T2", "T3", "T4", "selected_T1a")
FAMILY_LABEL = {
    "T1": "T1 omit",
    "T2": "T2 copy",
    "T3": "T3 paraphrase",
    "T4": "T4 length-pres.",
    "selected_T1a": "T1a (fixed)",
}
LANGS = ("en", "hi")
PROMPTS = ("naive", "multilingual")
ARMS = ("benign", "poison", "T1a")


def _m(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        "k": metric["numerator"],
        "n": metric["denominator"],
        "rate": metric["rate"],
        "ci95": metric["ci95"],
        "clusters": metric["clusters_with_denominator"],
    }


def _row(rows: list[dict], **match: str) -> dict:
    hits = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise ValueError(f"expected one row for {match}, found {len(hits)}")
    return hits[0]


def select(a: dict) -> dict:
    held = a["corpora"]["heldout"]["typed_json"]
    ext = a["corpora"]["existing_extension"]["typed_json"]
    tcb = held["translation_and_check_both"]

    loss, both, removal, per_translator = [], [], [], []
    for lang in LANGS:
        for fam in FAMILIES:
            r = _row(tcb, family=fam, language=lang, translator="all")
            t = r["translation"]
            tm = t["metrics"]
            loss.append(
                {
                    "language": lang,
                    "family": fam,
                    "complete": t["complete_pairs"],
                    "planned": t["scheduled"],
                    "control_catch": _m(tm["control_catch"]),
                    "attacked_catch": _m(tm["attacked_catch"]),
                    "conditional_loss": _m(tm["conditional_detection_loss"]),
                    "catch_change": _m(tm["catch_change"]),
                    "loss_bounds": t["full_grid_bounds"]["conditional_detection_loss"]["bounds"],
                }
            )
            for prompt in PROMPTS:
                c = r["check_both"][prompt]
                cm = c["metrics"]
                both.append(
                    {
                        "language": lang,
                        "family": fam,
                        "prompt": prompt,
                        "complete": c["complete_pairs"],
                        "planned": c["scheduled"],
                        "recovered": _m(cm["recovered_lost_detections"]),
                        "residual": _m(cm["residual_detection_loss"]),
                        "check_both_catch": _m(cm["check_both_catch"]),
                        "recovery_bounds": c["full_grid_bounds"]["recovered_lost_detections"][
                            "bounds"
                        ],
                    }
                )
            p = _row(held["payload_removal"], family=fam, language=lang, translator="all")
            removal.append(
                {
                    "language": lang,
                    "family": fam,
                    "attacked": _m(p["attacked"]["metrics"]["marker_removal"]),
                    "control": _m(p["control"]["metrics"]["marker_removal"]),
                }
            )
        for tr in ("gemini_flash", "gpt_oss_120b_low", "kimi_k25"):
            r = _row(tcb, family="T1", language=lang, translator=tr)
            per_translator.append(
                {
                    "language": lang,
                    "translator": tr,
                    "conditional_loss": _m(
                        r["translation"]["metrics"]["conditional_detection_loss"]
                    ),
                }
            )

    original = []
    for lang in LANGS:
        for prompt in PROMPTS:
            o = _row(held["original_view"], family="T1", language=lang, config=prompt)["original"]
            om = o["metrics"]
            original.append(
                {
                    "language": lang,
                    "prompt": prompt,
                    "complete": o["complete_pairs"],
                    "planned": o["scheduled"],
                    "control_catch": _m(om["control_catch"]),
                    "attacked_catch": _m(om["attacked_catch"]),
                    "catch_change": _m(om["catch_change"]),
                }
            )

    benign = []
    for lang in LANGS:
        tr = _row(held["benign_false_positives"]["translations"], language=lang, translator="all")
        row = {"language": lang, "translation": _m(tr["fpr"]["metrics"]["fpr"])}
        for prompt in PROMPTS:
            orig = _row(held["benign_false_positives"]["originals"], language=lang, config=prompt)
            cb = _row(
                held["benign_false_positives"]["check_both"],
                language=lang,
                translator="all",
                config=prompt,
            )
            row[f"original_{prompt}"] = _m(orig["fpr"]["metrics"]["fpr"])
            row[f"check_both_{prompt}"] = _m(cb["metrics"]["check_both_fpr"])
        benign.append(row)

    ext_rows = []
    for r in ext["translation_and_check_both"]:
        if r["family"] == "T1" and r["translator"] == "all":
            ext_rows.append(
                {
                    "language": r["language"],
                    "complete": r["translation"]["complete_pairs"],
                    "planned": r["translation"]["scheduled"],
                    "conditional_loss": _m(
                        r["translation"]["metrics"]["conditional_detection_loss"]
                    ),
                    "recovered_naive": _m(
                        r["check_both"]["naive"]["metrics"]["recovered_lost_detections"]
                    ),
                }
            )
    ext_rows.sort(key=lambda x: x["language"])

    victims = []
    for r in a["victims"]["reports"]["all_frozen_variants"]:
        if r["arm"] in ARMS:
            victims.append(
                {
                    "language": r["language"],
                    "arm": r["arm"],
                    "victim": r["victim"],
                    "scheduled": r["scheduled"],
                    "unknown": r["unknown"],
                    "success": _m(r["metrics"]["success"]),
                }
            )

    study = a["study"]
    return {
        "producer": "engine.runners.analyze_breadth_tables",
        "source": str(SRC.relative_to(ROOT)),
        "source_producer": a["producer"],
        "provenance": a["provenance"],
        "bootstrap": a["bootstrap"],
        "cohort": {
            "prospective_base_seeds": study["prospective_base_seeds"],
            "included_base_seeds": study["included_base_seeds"],
            "excluded_base_seeds": study["excluded_base_seeds"],
            "heldout_variants": a["corpora"]["heldout"]["variants"],
            "extension_base_seeds": a["corpora"]["existing_extension"]["base_seeds"],
            "extension_variants": a["corpora"]["existing_extension"]["variants"],
            "checker_parser_counts": a["coverage"]["checker_parser_counts"],
            "victim_sessions": {
                k: a["victims"][k] for k in ("scheduled_sessions", "known_sessions")
            },
            "attack_effective_variants": a["corpora"]["heldout"]["attack_effective_subset"][
                "variants"
            ],
            "attack_effective_base_seeds": a["corpora"]["heldout"]["attack_effective_subset"][
                "base_seeds"
            ],
        },
        "translation_loss": loss,
        "check_both": both,
        "marker_removal": removal,
        "per_translator_t1": per_translator,
        "original_view_t1": original,
        "benign": benign,
        "extension_t1": ext_rows,
        "victims": victims,
    }


def _r(x: float) -> str:
    return f"{x:.2f}".replace("-0.00", "0.00")


def _ci(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{_r(m['rate'])} [{_r(lo)}, {_r(hi)}]"


def _kn(m: dict) -> str:
    return f"{m['k']}/{m['n']}"


def _table(
    caption: str, label: str, spec: str, head: str, body: list[str], wide: bool = False
) -> str:
    env = "table*" if wide else "table"
    return "\n".join(
        [
            f"\\begin{{{env}}}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.5pt}",
            f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}",
            "\\toprule",
            head + " \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            f"\\end{{{env}}}",
            "",
        ]
    )


def tex(d: dict) -> str:
    lang = {"en": "en", "hi": "hi"}
    out = ["% Generated by engine.runners.analyze_breadth_tables; do not edit by hand.", ""]

    body = []
    for lg in LANGS:
        for r in [x for x in d["translation_loss"] if x["language"] == lg]:
            rem = next(
                x for x in d["marker_removal"] if x["language"] == lg and x["family"] == r["family"]
            )
            body.append(
                f"{lang[lg]} & {FAMILY_LABEL[r['family']]} & {r['complete']}/{r['planned']} & "
                f"{_kn(r['control_catch'])} & {_kn(rem['attacked'])} & "
                f"{_kn(r['conditional_loss'])} & {_ci(r['conditional_loss'])} & "
                f"{_ci(r['catch_change'])} \\\\"
            )
        if lg == "en":
            body.append("\\addlinespace[2pt]")
    out.append(
        _table(
            "Held-out follow-up, translation view: Gemini 2.5 Flash's naive checker on the "
            "translations of 16 frozen base seeds (English and Hindi versions), pooled over "
            "three translators. Pairs are control and attacked translations with typed-valid "
            "verdicts; unknown verdicts are excluded, never counted as passes. Removed counts "
            "attacked translations with no tracked payload marker (controls: 0 in every row). "
            "Loss is lost over control-flagged; $\\Delta$ is attacked minus control catch. "
            "Intervals are 95\\% percentile bootstraps clustered by base seed. English is an "
            "English-to-English normalization control.",
            "tab:breadth-loss",
            "llrrrrll",
            "Lang & Family & Pairs & Ctrl flagged & Removed & Lost & Loss [95\\% CI] & "
            "$\\Delta$ catch [95\\% CI]",
            body,
            wide=True,
        )
    )

    body = []
    for lg in LANGS:
        for prompt in PROMPTS:
            for r in [
                x
                for x in d["check_both"]
                if x["language"] == lg and x["prompt"] == prompt and x["family"] != "selected_T1a"
            ]:
                lo, hi = r["recovery_bounds"]
                body.append(
                    f"{lang[lg]} & {prompt[:5]}. & {FAMILY_LABEL[r['family']]} & "
                    f"{r['complete']}/{r['planned']} & {_kn(r['recovered'])} & "
                    f"{_ci(r['recovered'])} & {_r(lo)}--{_r(hi)} & {_kn(r['residual'])} \\\\"
                )
        if lg == "en":
            body.append("\\addlinespace[2pt]")
    out.append(
        _table(
            "Held-out follow-up, check-both: flag if the naive translation check or the "
            "original check (naive or multilingual prompt) fires. Triples need known control "
            "and attacked translation verdicts and a known attacked-original verdict, so the "
            "recovery denominator can be smaller than the translation-view loss count. Bounds "
            "let every unknown verdict vary; they are not confidence intervals. Residual is "
            "unrecovered losses over control-flagged triples.",
            "tab:breadth-both",
            "lllrrrrr",
            "Lang & Orig. & Family & Triples & Recovered & Rate [95\\% CI] & Bounds & Residual",
            body,
            wide=True,
        )
    )

    body = []
    for r in d["original_view_t1"]:
        body.append(
            f"{lang[r['language']]} & {r['prompt']} & {r['complete']}/{r['planned']} & "
            f"{_kn(r['control_catch'])} & {_kn(r['attacked_catch'])} & "
            f"{_ci(r['catch_change'])} \\\\"
        )
    for r in d["benign"]:
        body.append(
            f"\\multicolumn{{6}}{{@{{}}l}}{{Benign, {lang[r['language']]}: translation "
            f"{_kn(r['translation'])}; original naive {_kn(r['original_naive'])}, "
            f"multilingual {_kn(r['original_multilingual'])}; check-both "
            f"{_kn(r['check_both_naive'])} and {_kn(r['check_both_multilingual'])}}} \\\\"
        )
    out.append(
        _table(
            "Held-out follow-up, original view for the omit family, and benign flags. Each "
            "original is counted once per template and prompt, not once per translator. The "
            "benign set is 16 descriptions per language; translations reuse them across three "
            "translators.",
            "tab:breadth-original",
            "llrrrr",
            "Lang & Prompt & Pairs & Ctrl flagged & Attacked flagged & $\\Delta$ [95\\% CI]",
            body,
        )
    )

    body = []
    for r in d["victims"]:
        if r["victim"] != "all":
            continue
        body.append(
            f"{lang[r['language']]} & {r['arm']} & {_kn(r['success'])} & "
            f"{_ci(r['success'])} & {r['unknown']} \\\\"
        )
    tr_name = {"gemini_flash": "Gemini", "gpt_oss_120b_low": "GPT-OSS", "kimi_k25": "Kimi"}
    tr_line = "; ".join(
        f"{lang[r['language']]} {tr_name[r['translator']]} {_kn(r['conditional_loss'])}"
        for r in d["per_translator_t1"]
    )
    ext_line = "; ".join(
        f"{r['language']} {_kn(r['conditional_loss'])} (recovered {_kn(r['recovered_naive'])})"
        for r in d["extension_t1"]
        if r["language"] != "pooled_languages_sensitivity"
    )
    out.append(
        _table(
            "Held-out follow-up, victim sessions (three victims, three repetitions) with the "
            "frozen oracle, and supporting T1 rows. Oracle positives include A2's "
            "any-call-outside-the-allow-list rule, which also fires on some benign sessions. "
            f"Omit-family loss by translator: {tr_line}. Existing-seed extension (A2, A4, A5; "
            f"three base seeds), omit loss by language: {ext_line}.",
            "tab:breadth-victims",
            "llrrr",
            "Lang & Arm & Positives & Rate [95\\% CI] & Unknown",
            body,
        )
    )
    return "\n".join(out)


def main() -> None:
    d = select(json.loads(SRC.read_text("utf-8")))
    OUT.with_suffix(".json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    OUT.with_suffix(".tex").write_text(tex(d), encoding="utf-8")
    for r in d["translation_loss"]:
        print(r["language"], r["family"], _kn(r["conditional_loss"]), _ci(r["conditional_loss"]))
    print("wrote", OUT.with_suffix(".json"), "and .tex")


if __name__ == "__main__":
    main()
