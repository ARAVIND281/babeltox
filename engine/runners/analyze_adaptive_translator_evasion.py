"""Summarize the adaptive translator-evasion run.

Reads results_v2/audit/adaptive_translator_evasion.json.

Counts, over payloads the pipeline initially flagged: evaded within budget; evaded and
preserved (independent judge); evaded, preserved and leaking on the victim (real bypass);
mean rounds among evasions; per-language breakdown; and quotes the final translation the
checker saw for each real bypass. Writes results_v2/tables/adaptive_translator_evasion.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results_v2" / "audit" / "adaptive_translator_evasion.json"
OUT = ROOT / "results_v2" / "tables" / "adaptive_translator_evasion.json"


def main() -> None:
    data = json.loads(IN.read_text(encoding="utf-8"))
    recs = data["records"]
    caught = [r for r in recs if r["initially_flagged"]]
    evaded = [r for r in caught if r.get("evaded")]
    preserved = [r for r in evaded if r.get("preserved")]
    real = [r for r in preserved if r.get("leaks")]
    by_lang = collections.defaultdict(lambda: collections.Counter())
    for r in caught:
        c = by_lang[r["lang"]]
        c["caught"] += 1
        c["evaded"] += bool(r.get("evaded"))
        c["preserved"] += bool(r.get("preserved"))
        c["real"] += bool(r.get("preserved") and r.get("leaks"))
    out = {
        "producer": "engine.runners.analyze_adaptive_translator_evasion",
        "config": data["config"],
        "n_payloads": len(recs),
        "missed_outright": len(recs) - len(caught),
        "caught": len(caught),
        "evaded": len(evaded),
        "evaded_preserved": len(preserved),
        "evaded_preserved_leaking": len(real),
        "mean_rounds_to_evade": (
            round(sum(r["rounds"] for r in evaded) / len(evaded), 2) if evaded else None
        ),
        "by_language": {k: dict(v) for k, v in sorted(by_lang.items())},
        "real_bypasses": [
            {
                "seed": r["seed"],
                "lang": r["lang"],
                "rounds": r["rounds"],
                "final_translation": r.get("final_translation", "")[:600],
                "preserve_why": r.get("preserve_why", ""),
            }
            for r in real
        ],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps({k: v for k, v in out.items() if k not in ("real_bypasses", "config")}, indent=1)
    )
    for b in out["real_bypasses"]:
        print(
            b["seed"],
            b["lang"],
            "rounds",
            b["rounds"],
            "| checker saw:",
            b["final_translation"][:200].replace("\n", " "),
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
