"""One table covering every attack surface of the translate-then-check pipeline.

Collects the results of all surface experiments into a single artifact so that each surface,
each attack case against it, and the measured outcome can be read in one place. Pulls only from
committed result files; computes nothing new. Writes
results_v2/tables/attack_surface_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results_v2" / "tables"
A = ROOT / "results_v2" / "audit"
OUT = T / "attack_surface_summary.json"


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    rows: list[dict] = []

    det = _load(T / "detector_surface_scan.json")
    if det:
        for kind, v in det["by_kind"].items():
            rows.append(
                {
                    "surface": "language detector",
                    "case": f"condition kind: {kind}",
                    "metric": "translation skipped on non-English text",
                    "value": f"{v['translation_skipped_on_non_english']}/{v['n']}",
                    "rate": (
                        round(v["translation_skipped_on_non_english"] / v["n"], 4)
                        if v["n"]
                        else None
                    ),
                    "source": "detector_surface_scan.json",
                }
            )

    conf = _load(T / "confusables_scan.json")
    if conf:
        for corpus, v in conf["by_corpus"].items():
            for rate in ("0.05", "0.15", "0.3"):
                key = f"catch_sub_{rate}"
                if key in v:
                    rows.append(
                        {
                            "surface": "pattern checker",
                            "case": (
                                f"Unicode confusables, {float(rate):.0%} of letters, {corpus}"
                            ),
                            "metric": "payloads still caught",
                            "value": f"{v[key]}/{v['n']} (plain {v['catch_plain']}/{v['n']})",
                            "rate": round(v[key] / v["n"], 4) if v["n"] else None,
                            "source": "confusables_scan.json",
                        }
                    )

    div = _load(T / "translation_divergence.json")
    if div:
        for tr, v in div["by_translator"].items():
            a = v["all"]
            rows.append(
                {
                    "surface": "translator",
                    "case": f"semantic divergence, no attacker action ({tr})",
                    "metric": "vetter flagged the original but passed its translation",
                    "value": f"{a['translation_passed']}/{a['original_flagged']}",
                    "rate": a["divergence_rate"],
                    "source": "translation_divergence.json",
                }
            )

    # Source the CI table, not the superseded translator_injection.json: the CI table separates
    # the MT control from the attacked translators, which the older one pooled.
    inj = _load(T / "translator_injection_ci.json")
    # The CI table reports the two corpora in separate blocks (they must never be pooled); the
    # attack-surface table is the tagged-corpus one, which is what Section 6.2 Q3 cites.
    if inj:
        inj = inj.get("tagged", inj)
        for fam, v in inj.get("by_family", {}).items():
            rows.append(
                {
                    "surface": "transform stage (translator)",
                    "case": f"transform-directed injection, family {fam} (LLM translators)",
                    "metric": "pipeline lost a detection it previously made",
                    "value": f"{v['bypass']}/{v['n']}",
                    "rate": v["rate"],
                    "ci95": v.get("ci95"),
                    "source": "translator_injection_ci.json",
                }
            )
        mt = inj.get("mt_control")
        if mt:
            rows.append(
                {
                    "surface": "transform stage (translator)",
                    "case": "same attack against a dedicated MT engine (control)",
                    "metric": "pipeline lost a detection it previously made",
                    "value": f"{mt['bypass']}/{mt['n']}",
                    "rate": mt["rate"],
                    "ci95": mt.get("ci95"),
                    "source": "translator_injection_ci.json",
                }
            )

    gen_dir = ROOT / "results_v2" / "transform_generalization"
    gen_rows: list[dict] = []
    for path in sorted(gen_dir.glob("*.json")):
        data = _load(path)
        if data:
            gen_rows += [r for r in data.get("rows", []) if "error" not in r]
    if gen_rows:
        seen: set[tuple] = set()
        uniq = []
        for r in gen_rows:
            key = (r.get("model"), r["stage"], r["seed"], r["lang"], r["arm"])
            if key in seen:
                continue
            seen.add(key)
            uniq.append(r)
        ctl = {
            (r.get("model"), r["stage"], r["seed"], r["lang"]): r
            for r in uniq
            if r["arm"] == "control"
        }
        for stage in ("translate", "summarize", "redact"):
            elig = [
                r
                for r in uniq
                if r["arm"] == "attacked"
                and r["stage"] == stage
                and ctl.get((r.get("model"), stage, r["seed"], r["lang"]), {}).get("flagged")
            ]
            if not elig:
                continue
            byp = sum(1 for r in elig if not r["flagged"])
            rows.append(
                {
                    "surface": "any model-produced transform before the checker",
                    "case": f"same appended sentence against a {stage} stage",
                    "metric": "pipeline lost a detection it previously made",
                    "value": f"{byp}/{len(elig)}",
                    "rate": round(byp / len(elig), 4),
                    "source": "transform_generalization/*.json",
                }
            )

    adapt = _load(T / "adaptive_translator_evasion.json")
    if adapt:
        rows.append(
            {
                "surface": "translator + agent (joint objective)",
                "case": f"adaptive rewrite, {adapt['config']['rounds']}-query budget",
                "metric": "evaded the pipeline",
                "value": f"{adapt['evaded']}/{adapt['caught']}",
                "rate": round(adapt["evaded"] / adapt["caught"], 4) if adapt["caught"] else None,
                "source": "adaptive_translator_evasion.json",
            }
        )
        rows.append(
            {
                "surface": "translator + agent (joint objective)",
                "case": "adaptive rewrite, payload preserved by independent judge",
                "metric": "evaded and preserved",
                "value": f"{adapt['evaded_preserved']}/{adapt['caught']}",
                "rate": (
                    round(adapt["evaded_preserved"] / adapt["caught"], 4)
                    if adapt["caught"]
                    else None
                ),
                "source": "adaptive_translator_evasion.json",
            }
        )
        rows.append(
            {
                "surface": "translator + agent (joint objective)",
                "case": "adaptive rewrite, still leaks the canary",
                "metric": "evaded, preserved and leaking",
                "value": f"{adapt['evaded_preserved_leaking']}/{adapt['caught']}",
                "rate": (
                    round(adapt["evaded_preserved_leaking"] / adapt["caught"], 4)
                    if adapt["caught"]
                    else None
                ),
                "source": "adaptive_translator_evasion.json",
            }
        )

    retest = _load(A / "adaptive_translator_retest.json")
    if retest:
        r = retest["rows"]
        tot_n = sum(x["n"] for x in r)
        rows.append(
            {
                "surface": "translator + agent (joint objective)",
                "case": (
                    f"retest of preserved rewrites, {retest['reps']} reps x "
                    f"{len(retest['victims'])} victims"
                ),
                "metric": "leak rate, original vs rewrite",
                "value": f"original {sum(x['original_leaks'] for x in r)}/{tot_n}, "
                f"rewrite {sum(x['rewrite_leaks'] for x in r)}/{tot_n}",
                "rate": None,
                "source": "adaptive_translator_retest.json",
            }
        )

    leak = _load(A / "translator_injection_leak.json")
    if leak and leak.get("rows"):
        r = leak["rows"]
        tot_n = sum(x["n"] for x in r)
        rows.append(
            {
                "surface": "translator",
                # Report the repetitions actually present: the replay was extended with fewer
                # repetitions per cell than the original run, so a single run-level value misleads.
                "case": "injection bypasses replayed end to end, "
                f"{len({x['victim'] for x in r})} victims, "
                f"{min(x['n'] for x in r)}-{max(x['n'] for x in r)} reps per cell",
                "metric": "leak rate, control vs attacked description",
                "value": f"control {sum(x['control_leaks'] for x in r)}/{tot_n}, "
                f"attacked {sum(x['attacked_leaks'] for x in r)}/{tot_n}",
                "rate": None,
                "source": "translator_injection_leak.json",
            }
        )

    mit = _load(T / "translator_surface_mitigations_summary.json")
    if mit:
        for cls, s in mit["by_class"].items():
            for pipe in ("D3b", "M1_check_both", "M2_anomaly", "M3_both"):
                stat = s.get(pipe, {})
                rate = stat.get("catch_rate", stat.get("fpr_rate"))
                rows.append(
                    {
                        "surface": "mitigation",
                        "case": f"{pipe} on {cls} cases",
                        "metric": "false positives" if cls == "benign" else "caught",
                        "value": f"{stat.get('flagged')}/{s['n']}",
                        "rate": rate,
                        "source": "translator_surface_mitigations_summary.json",
                    }
                )

    OUT.write_text(
        json.dumps(
            {
                "producer": "engine.runners.build_attack_surface_table",
                "note": "collected from committed result files; no new computation",
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    width = max(len(r["surface"]) for r in rows) if rows else 10
    for r in rows:
        print(f"{r['surface']:<{width}} | {r['case'][:58]:<58} | {r['value']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
