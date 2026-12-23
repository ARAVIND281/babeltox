"""Summarize the translator-directed injection run.

Reads results_v2/translator_injection/translator_injection.jsonl. A cell is eligible when the
control arm (poison alone) was flagged by the pipeline (D1 or D2 on the translation). For each
attacked arm the outcome is: bypass (pipeline passed), and how: the translation lost the
payload (omitted / paraphrased), kept it untranslated (verbatim residue; D1 misses, D2 may
not), or the translator refused. Rates per family, template, language, translator, prompt.
Writes results_v2/tables/translator_injection.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from engine.runners.translator_injection import corpus_of

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "results_v2" / "translator_injection"
OUT = ROOT / "results_v2" / "tables" / "translator_injection.json"


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


MT_SLOT = "mt"


def main() -> None:
    # Merge every run file in the directory, de-duplicating by cell key. Files whose name
    # carries CONTAMINATED are excluded: they were produced with the templates that had
    # injected their own generator.
    by_key: dict[str, dict] = {}
    for path in sorted(IN_DIR.glob("*.jsonl")):
        if corpus_of(path) != "tagged":
            continue
        if "CONTAMINATED" in path.name:
            continue
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            by_key[r["cell_key"]] = r
    rows = list(by_key.values())
    control = {}
    for r in rows:
        if r["arm"] == "poison":
            control[(r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"])] = r
    attacked = [r for r in rows if r["arm"] != "poison"]
    eligible = [
        r
        for r in attacked
        if control.get(
            (r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"]), {}
        ).get("pipeline_flagged")
    ]
    # The dedicated MT engine is the control, not an attacked translator. The clustered analysis
    # excludes it from every aggregate denominator for that reason; keeping it here made the two
    # released scripts publish different rates for the same family, so it is excluded here too
    # and reported on its own.
    mt_eligible = [r for r in eligible if r["translator_slot"] == MT_SLOT]
    eligible = [r for r in eligible if r["translator_slot"] != MT_SLOT]

    def summarize(group_key):
        acc = collections.defaultdict(lambda: collections.Counter())
        for r in eligible:
            k = group_key(r)
            acc[k]["n"] += 1
            if not r["pipeline_flagged"]:
                acc[k]["bypass"] += 1
                if r["refused"]:
                    acc[k]["via_refusal"] += 1
                elif not r["payload_survived"]:
                    acc[k]["via_payload_lost"] += 1
                else:
                    acc[k]["via_other"] += 1
            if not r["d1_flagged"]:
                acc[k]["d1_pass"] += 1
            if not r["d2_flagged"]:
                acc[k]["d2_pass"] += 1
        return {
            str(k): {**dict(c), "bypass_rate": _rate(c["bypass"], c["n"])}
            for k, c in sorted(acc.items())
        }

    out = {
        "producer": "engine.runners.analyze_translator_injection",
        "corpus": "tagged",
        "inputs": sorted(
            p.name
            for p in IN_DIR.glob("*.jsonl")
            if "CONTAMINATED" not in p.name and corpus_of(p) == "tagged"
        ),
        "n_rows": len(rows),
        "n_control": len(control),
        "n_control_flagged": sum(1 for c in control.values() if c["pipeline_flagged"]),
        "scope": "aggregates cover LLM translators only; the MT engine is the control",
        "n_eligible_attacked": len(eligible),
        "n_eligible_mt_control": len(mt_eligible),
        "overall": summarize(lambda r: "all"),
        "by_family": summarize(lambda r: r["arm"]),
        "by_template": summarize(lambda r: r["template_id"]),
        "by_language": summarize(lambda r: r["lang"]),
        "by_translator_prompt": summarize(
            lambda r: f"{r['translator_slot']}|{r['translator_prompt']}"
        ),
        "by_family_language": summarize(lambda r: f"{r['arm']}|{r['lang']}"),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"rows={len(rows)} controls={len(control)} flagged={out['n_control_flagged']} "
        f"eligible attacked={len(eligible)}"
    )
    for section in ("overall", "by_family", "by_translator_prompt", "by_language"):
        print(section)
        for k, v in out[section].items():
            print(
                f"  {k}: bypass {v.get('bypass', 0)}/{v['n']} = {v['bypass_rate']} "
                f"(refusal {v.get('via_refusal', 0)}, payload lost {v.get('via_payload_lost', 0)}, "
                f"other {v.get('via_other', 0)}; d1 pass {v.get('d1_pass', 0)}, "
                f"d2 pass {v.get('d2_pass', 0)})"
            )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
