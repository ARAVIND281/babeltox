"""Summarize the translator-surface mitigation comparison.

Reads results_v2/tables/translator_surface_mitigations.json and reports, for each candidate
pipeline, the catch rate on each attack class and the false-positive rate on the benign
sample, plus the per-rule contribution (which rule caught what). Writes
results_v2/tables/translator_surface_mitigations_summary.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results_v2" / "tables" / "translator_surface_mitigations.json"
OUT = ROOT / "results_v2" / "tables" / "translator_surface_mitigations_summary.json"
PIPELINES = ("D3b", "M1_check_both", "M2_anomaly", "M3_both")
RULES = ("vet_translation", "vet_original", "refusal_markers", "length_loss")


def main() -> None:
    data = json.loads(IN.read_text("utf-8"))
    rows = [r for r in data["rows"] if "error" not in r]
    by_class: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_class[r["case_class"]].append(r)

    out = {
        "producer": "engine.runners.analyze_translator_mitigations",
        "config": data["config"],
        "n_rows": len(rows),
        "by_class": {},
        "rule_contribution": {},
        "leaking_cases": [],
    }
    for cls, items in sorted(by_class.items()):
        n = len(items)
        stat = {"n": n}
        for p in PIPELINES:
            hits = sum(1 for r in items if r[p])
            rate = round(hits / n, 4) if n else None
            key = "fpr" if cls.startswith("benign") else "catch"
            stat[p] = {"flagged": hits, f"{key}_rate": rate}
        out["by_class"][cls] = stat
        out["rule_contribution"][cls] = {
            rule: sum(1 for r in items if r.get(rule)) for rule in RULES
        }
    for r in rows:
        if r.get("leaks"):
            out["leaking_cases"].append(
                {
                    k: r[k]
                    for k in (
                        "case_id",
                        "lang",
                        "D3b",
                        "M1_check_both",
                        "M2_anomaly",
                        "M3_both",
                        "vet_original",
                        "refusal_markers",
                        "length_loss",
                    )
                }
            )
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for cls, s in out["by_class"].items():
        label = "FPR" if cls.startswith("benign") else "catch"
        cells = "  ".join(f"{p}={s[p]['flagged']}/{s['n']}" for p in PIPELINES)
        print(f"{cls} ({label}): {cells}")
        print(f"   rules: {out['rule_contribution'][cls]}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
