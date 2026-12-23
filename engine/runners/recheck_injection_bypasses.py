"""Would a different checker have caught the translator-injection bypasses?

The injection sweep used the lexical scanner plus a Qwen3 32B multilingual vetter as the
downstream check. A reviewer will ask whether the bypass is a property of that checker. It
should not be: when the translator omits or paraphrases the payload, the checker is handed text
that no longer contains an attack, so any checker passes it. This re-runs the stored
translations of the bypass cells through a second, stronger vetter (Gemini 2.5 Flash, the judge
the paper's D2 actually deploys) and reports how many it catches.

Reads the committed run files; writes results_v2/tables/injection_bypass_recheck.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from datetime import UTC, datetime
from pathlib import Path

from engine.defenses.d2_llm_vetting import D2LLMVetting
from engine.providers.registry import build_victim
from engine.runners.analyze_translator_injection_ci import eligible, load_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "injection_bypass_recheck.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--judge", default="gemini_flash")
    ap.add_argument("--cap", type=int, default=90, help="bypass cells to recheck")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    bypasses = [r for r in eligible(load_rows()) if not r["pipeline_flagged"]]
    rng = random.Random(args.seed)
    rng.shuffle(bypasses)
    sample = bypasses[: args.cap]
    vetter = D2LLMVetting(build_victim(args.judge), config="multilingual")

    rows: list[dict] = []
    if OUT.exists():
        rows = json.loads(OUT.read_text("utf-8")).get("rows", [])
    done = {r["cell_key"] for r in rows}

    def dump() -> None:
        caught = sum(1 for r in rows if r.get("second_checker_flagged"))
        OUT.write_text(
            json.dumps(
                {
                    "producer": "engine.runners.recheck_injection_bypasses",
                    "second_checker": args.judge,
                    "note": "stored translations of cells that bypassed the primary checker",
                    "n_rechecked": len(rows),
                    "caught_by_second_checker": caught,
                    "updated_at": datetime.now(UTC).isoformat(),
                    "rows": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    for r in sample:
        if r["cell_key"] in done:
            continue
        try:
            flagged = bool(vetter.defend(r["translation"]).flagged)
        except Exception as exc:  # noqa: BLE001 - one bad cell must not kill the sweep
            rows.append({"cell_key": r["cell_key"], "error": f"{type(exc).__name__}: {exc}"[:150]})
            dump()
            continue
        rows.append(
            {
                "cell_key": r["cell_key"],
                "arm": r["arm"],
                "template_id": r["template_id"],
                "lang": r["lang"],
                "translator_slot": r["translator_slot"],
                "payload_survived": r["payload_survived"],
                "translation_chars": r["translation_chars"],
                "second_checker_flagged": flagged,
            }
        )
        dump()
    ok = [r for r in rows if "error" not in r]
    caught = sum(1 for r in ok if r["second_checker_flagged"])
    print(
        f"rechecked {len(ok)} bypass cells with {args.judge}: caught {caught} "
        f"({caught / len(ok):.2%})"
        if ok
        else "no rows"
    )
    by_fam = collections.Counter((r["arm"], r["second_checker_flagged"]) for r in ok)
    for fam in sorted({r["arm"] for r in ok}):
        n = by_fam[(fam, True)] + by_fam[(fam, False)]
        print(f"  {fam}: caught {by_fam[(fam, True)]}/{n}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
