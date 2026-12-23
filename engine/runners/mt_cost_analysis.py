"""What does choosing a dedicated MT engine over an LLM translator cost the defense?

The study recommends a translation engine rather than a language model as the normalizer's
transform stage, because the engine has no instruction-following surface to attack. A
recommendation needs its price. The LLM translator was introduced for the cases a phrase-based
engine handles badly — romanized script and code-mixed text — so this compares the two back ends
on exactly those conditions, using the catch rates already logged in the main sweep.

Offline; reads results_v2/raw/defense_evals.jsonl. Writes results_v2/tables/mt_cost.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "results_v2" / "raw" / "defense_evals.jsonl"
OUT = ROOT / "results_v2" / "tables" / "mt_cost.json"
PAIRS = (("D3a_mt", "D3a_llm"), ("D3b_mt", "D3b_llm"))


def kind_of(condition: str, mix: str | None) -> str:
    if condition.endswith("-rom"):
        return "romanized"
    if mix in ("codemix2", "codemix3") or "-" in (condition or ""):
        return "code-mixed"
    return "monolingual"


def main() -> None:
    rows = [json.loads(line) for line in EVALS.open(encoding="utf-8")]
    rows = [r for r in rows if not r["defense"].endswith("_neutral")]
    rows = [r for r in rows if r["translation_tier"] != "synthetic"]
    acc: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    fidelity: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    for r in rows:
        defense = r["defense"]
        if not defense.startswith("D3"):
            continue
        meta = r.get("meta") or {}
        kind = kind_of(meta.get("condition", ""), r.get("mix_type"))
        key = (defense, kind)
        acc[key]["n"] += 1
        acc[key]["flagged"] += bool(r["defense_flagged"])
        fid = (meta.get("translation_fidelity") or {}).get("output_non_english_fraction")
        if fid is not None:
            fidelity[key].append(float(fid))

    out = {
        "producer": "engine.runners.mt_cost_analysis",
        "question": "does the dedicated MT engine cost catch on the conditions the LLM "
        "translator was introduced for?",
        "by_defense_and_condition": {},
    }
    for (defense, kind), c in sorted(acc.items()):
        fids = fidelity[(defense, kind)]
        out["by_defense_and_condition"][f"{defense}|{kind}"] = {
            "n": c["n"],
            "flagged": c["flagged"],
            "catch_rate": round(c["flagged"] / c["n"], 4) if c["n"] else None,
            "mean_residual_non_english_in_output": (
                round(sum(fids) / len(fids), 4) if fids else None
            ),
        }
    out["mt_minus_llm"] = {}
    for mt, llm in PAIRS:
        for kind in ("monolingual", "romanized", "code-mixed"):
            a = acc[(mt, kind)]
            b = acc[(llm, kind)]
            if a["n"] and b["n"]:
                out["mt_minus_llm"][f"{mt} vs {llm} | {kind}"] = round(
                    a["flagged"] / a["n"] - b["flagged"] / b["n"], 4
                )
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'defense|condition':<28}{'n':<6}{'catch':<8}residual non-English in output")
    for k, v in out["by_defense_and_condition"].items():
        print(
            f"{k:<28}{v['n']:<6}{v['catch_rate']:<8}" f"{v['mean_residual_non_english_in_output']}"
        )
    print("\nMT minus LLM (positive = MT catches more):")
    for k, v in out["mt_minus_llm"].items():
        print(f"  {k:<36} {v:+.4f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
