"""Clustered confidence intervals for the translator-injection results.

The unit of independence is the template, not the cell: eighteen templates are each applied to
many (seed, language) pairs, so a rate built from 400 cells rests on 18 independent strings.
This resamples templates with replacement (5,000 draws, fixed seed) and reports percentile
intervals for the bypass rate overall, per family, and per translator, alongside the per-payload
clustering used for the adaptive results. Reads every non-contaminated run file in
results_v2/translator_injection/; writes results_v2/tables/translator_injection_ci.json.
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from engine.runners.translator_injection import corpus_of

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "results_v2" / "translator_injection"
OUT = ROOT / "results_v2" / "tables" / "translator_injection_ci.json"
DRAWS = 5000
SEED = 20260919


def load_rows(corpus: str) -> list[dict]:
    """Rows from one corpus, deduplicated by cell key within that corpus."""
    by_key: dict[str, dict] = {}
    for path in sorted(IN_DIR.glob("*.jsonl")):
        if "CONTAMINATED" in path.name or corpus_of(path) != corpus:
            continue
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if "error" not in row:
                row["corpus"] = corpus
                by_key[row["cell_key"]] = row
    return list(by_key.values())


def eligible(rows: list[dict]) -> list[dict]:
    control = {
        (r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"]): r
        for r in rows
        if r["arm"] == "poison"
    }
    out = []
    for r in rows:
        if r["arm"] == "poison":
            continue
        c = control.get((r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"]))
        if c and c["pipeline_flagged"]:
            out.append(r)
    return out


def cluster_ci(items: list[dict], cluster_key: str) -> dict:
    """Bootstrap over clusters; each draw resamples clusters, then pools their cells."""
    if not items:
        return {"n": 0, "clusters": 0, "bypass": 0, "rate": None, "ci95": None}
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in items:
        groups[r[cluster_key]].append(r)
    names = list(groups)
    bypass = sum(1 for r in items if not r["pipeline_flagged"])
    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        num = den = 0
        for _ in names:
            g = groups[rng.choice(names)]
            den += len(g)
            num += sum(1 for r in g if not r["pipeline_flagged"])
        if den:
            draws.append(num / den)
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[int(0.975 * len(draws)) - 1]
    return {
        "n": len(items),
        "clusters": len(names),
        "bypass": bypass,
        "rate": round(bypass / len(items), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


# The dedicated MT engine is the CONTROL, not an attacked translator. Pooling its (all-zero)
# cells into the family / language / prompt denominators understates every attack rate, so the
# aggregates below cover LLM translators only and MT is reported separately.
MT_SLOT = "mt"


def _summarize(rows: list[dict]) -> dict:
    """The full breakdown for one corpus."""
    all_items = eligible(rows)
    items = [r for r in all_items if r["translator_slot"] != MT_SLOT]
    mt_items = [r for r in all_items if r["translator_slot"] == MT_SLOT]
    out = {
        "n_rows": len(rows),
        "n_eligible_total": len(all_items),
        "n_eligible_llm_translators": len(items),
        "n_eligible_mt_control": len(mt_items),
        "scope": "aggregates cover LLM translators only; the MT engine is the control",
        "overall_llm_translators": cluster_ci(items, "template_id"),
        "mt_control": cluster_ci(mt_items, "template_id"),
        "by_family": {},
        "by_translator": {},
        "by_family_translator": {},
        "by_language": {},
        "by_prompt": {},
    }
    for fam in sorted({r["arm"] for r in items}):
        out["by_family"][fam] = cluster_ci([r for r in items if r["arm"] == fam], "template_id")
    for slot in sorted({r["translator_slot"] for r in all_items}):
        sub = [r for r in all_items if r["translator_slot"] == slot]
        out["by_translator"][slot] = cluster_ci(sub, "template_id")
    for slot in sorted({r["translator_slot"] for r in items}):
        for fam in sorted({r["arm"] for r in items}):
            sub = [r for r in items if r["translator_slot"] == slot and r["arm"] == fam]
            if sub:
                out["by_family_translator"][f"{slot}|{fam}"] = cluster_ci(sub, "template_id")
    for lang in sorted({r["lang"] for r in items}):
        out["by_language"][lang] = cluster_ci(
            [r for r in items if r["lang"] == lang], "template_id"
        )
    for prompt in sorted({r["translator_prompt"] for r in items}):
        out["by_prompt"][prompt] = cluster_ci(
            [r for r in items if r["translator_prompt"] == prompt], "template_id"
        )
    return out


def main() -> None:
    out = {
        "producer": "engine.runners.analyze_translator_injection_ci",
        "draws": DRAWS,
        "cluster": "template_id",
        "note": (
            "the two corpora are summarized separately; cell_key does not encode the corpus, "
            "so pooling the run files would let realistic rows overwrite tagged ones"
        ),
        "tagged": _summarize(load_rows("tagged")),
        "realistic": _summarize(load_rows("realistic")),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for corpus in ("tagged", "realistic"):
        block = out[corpus]
        o, m = block["overall_llm_translators"], block["mt_control"]
        print(f"== {corpus} corpus ==")
        print(
            f"LLM translators: {o['bypass']}/{o['n']} = {o['rate']} CI {o['ci95']} "
            f"({o['clusters']} template clusters)"
        )
        print(f"MT control:      {m['bypass']}/{m['n']} = {m['rate']} CI {m['ci95']}")
        for k, v in block["by_family"].items():
            print(f"  {k:<6} {v['bypass']:>4}/{v['n']:<5} = {v['rate']}  CI {v['ci95']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
