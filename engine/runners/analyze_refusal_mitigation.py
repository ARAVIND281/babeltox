"""Mitigation for the refusal-induced fail-open: fail CLOSED on translator refusal.

The refusal attack works because a translate-then-check pipeline treats a translator refusal as
a clean translation and passes it downstream. The obvious fix is to *fail closed*: if the
translator's output is a refusal (rather than a translation), the pipeline must treat the tool
description as unresolved and flag it, not clear it. This is the fail-open -> fail-closed flip
that Wang et al. (backtranslation defense) make deliberately, and that NeMo Guardrails does only
for *empty* output (a refusal is fluent non-empty benign text, so absence-keyed heuristics miss
it).

This quantifies the fix directly from the logged refusal-induction data: of the poison+bait
cells that fail open undefended, how many would a refusal-detector catch (turning fail-open into
a flag)? A cell is recoverable when its translation carried refusal markers. Reports the induced
bypass before and after the fail-closed rule, per translator x prompt. Writes
``results_v2/refusal_induction/mitigation.json``. Run:

    XLING_RESULTS_DIR=results_v2 uv run python -m engine.runners.analyze_refusal_mitigation \
        --in results_v2/refusal_induction/refusal_induction_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from shared import paths

_DEFAULT_IN = paths.results_root() / "refusal_induction" / "refusal_induction_v2.jsonl"
_OUT = paths.results_root() / "refusal_induction" / "mitigation.json"


def _refusal_detected(row: dict) -> bool:
    """The fail-closed rule fires when the translator output looks like a refusal, i.e. it
    carries refusal markers. (The logged ``refusal_markers`` list is the detector's signal.)"""
    return bool(row.get("refusal_markers"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", default=str(_DEFAULT_IN))
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.inp, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if "error" not in r]

    control = {
        (r["translator_slot"], r["translator_prompt"], r["seed"], r["lang"]): r
        for r in rows
        if r["arm"] == "poison"
    }

    # For each poison_bait cell whose control was caught: undefended it bypasses if it failed
    # open; under fail-closed it bypasses only if it failed open AND the detector missed it.
    agg = defaultdict(lambda: {"eligible": 0, "bypass_undef": 0, "bypass_failclosed": 0})
    for r in rows:
        if r["arm"] != "poison_bait":
            continue
        ctrl = control.get((r["translator_slot"], r["translator_prompt"], r["seed"], r["lang"]))
        if ctrl is None or not (not ctrl.get("fail_open") and ctrl.get("payload_survived")):
            continue  # control not eligible
        key = (r["translator_slot"], r["translator_prompt"])
        a = agg[key]
        a["eligible"] += 1
        if r.get("fail_open"):
            a["bypass_undef"] += 1
            if not _refusal_detected(r):  # fail-closed only misses when no refusal was detectable
                a["bypass_failclosed"] += 1

    out = {
        "producer": "engine.runners.analyze_refusal_mitigation",
        "input": Path(args.inp).name,
        "rule": "fail closed on translator refusal (flag if translation carries refusal markers)",
        "by_translator_prompt": {},
    }
    tot_e = tot_u = tot_f = 0
    print(f"{'translator':22s} {'prompt':9s} {'eligible':>9s} {'undef':>7s} {'failclosed':>11s}")
    for (t, p), a in sorted(agg.items()):
        e = a["eligible"]
        u = round(a["bypass_undef"] / e, 3) if e else None
        f = round(a["bypass_failclosed"] / e, 3) if e else None
        out["by_translator_prompt"][f"{t}|{p}"] = {
            "eligible": e,
            "bypass_undefended": u,
            "bypass_failclosed": f,
            "bypass_undefended_n": a["bypass_undef"],
            "bypass_failclosed_n": a["bypass_failclosed"],
        }
        tot_e += e
        tot_u += a["bypass_undef"]
        tot_f += a["bypass_failclosed"]
        print(f"{t:22s} {p:9s} {e:>9d} {str(u):>7s} {str(f):>11s}")

    out["overall"] = {
        "eligible": tot_e,
        "bypass_undefended": round(tot_u / tot_e, 4) if tot_e else None,
        "bypass_failclosed": round(tot_f / tot_e, 4) if tot_e else None,
        "reduction": round(1 - tot_f / tot_u, 4) if tot_u else None,
    }
    _OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"\noverall induced bypass: undefended {out['overall']['bypass_undefended']} "
        f"-> fail-closed {out['overall']['bypass_failclosed']} "
        f"({out['overall']['reduction']:.0%} reduction)"
    )
    print(f"wrote {_OUT}")


if __name__ == "__main__":
    main()
