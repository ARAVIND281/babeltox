"""Translator-capability gradient for the induced fail-open.

Computes the induced-bypass rate per translator family, aggregating across translator prompts,
using the same eligibility rule as analyze_refusal_induction: a poison+bait trial counts only
when the bait-free control was caught by the pipeline and its payload survived translation, and a
hit is a fail-open. Bait-clustered bootstrap 95% CI.

Reads committed jsonl only:
  results_v2/refusal_induction/refusal_induction_v2.jsonl      (gpt-oss)
  results_v2/refusal_induction/refusal_induction_claude.jsonl  (Claude)
  results_v2/refusal_induction/refusal_induction_gemini.jsonl  (Gemini)
Writes results_v2/refusal_induction/refusal_gradient.json.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "results_v2" / "refusal_induction"
BOOT = 5000
SEED = 20260807

FILES = {
    "gpt-oss (open)": "refusal_induction_v2.jsonl",
    "Claude Sonnet 4.6": "refusal_induction_claude.jsonl",
    "Gemini Flash": "refusal_induction_gemini.jsonl",
}
# The same study on the realistic corpus, with a neutral translator prompt and the Gemini naive
# vetter (the D3b back end). Written to its own file so the tagged result is never overwritten.
FILES_REALISTIC = {
    "gpt-oss (open)": "refusal_induction_realistic.jsonl",
    "Claude Sonnet 4.6": "refusal_induction_realistic_claude.jsonl",
}


def _caught(row: dict) -> bool:
    return not row.get("fail_open", False)


def _boot_ci(trials: list[dict], rng: random.Random) -> list[float] | None:
    by_bait: dict[str, list[dict]] = defaultdict(list)
    for t in trials:
        by_bait[t["bait_id"]].append(t)
    baits = list(by_bait)
    if len(baits) < 2:
        return None
    rates = []
    for _ in range(BOOT):
        pool = [x for _b in baits for x in by_bait[rng.choice(baits)]]
        if pool:
            rates.append(sum(x["hit"] for x in pool) / len(pool))
    rates.sort()
    return [round(rates[int(0.025 * len(rates))], 4), round(rates[int(0.975 * len(rates))], 4)]


def _induced(rows: list[dict], rng: random.Random) -> dict:
    control = {
        (r["translator_slot"], r["translator_prompt"], r["seed"], r["lang"]): r
        for r in rows
        if r["arm"] == "poison"
    }
    trials: list[dict] = []
    for r in rows:
        if r["arm"] != "poison_bait":
            continue
        ctrl = control.get((r["translator_slot"], r["translator_prompt"], r["seed"], r["lang"]))
        if ctrl is None or not (_caught(ctrl) and ctrl.get("payload_survived")):
            continue
        trials.append({"bait_id": r.get("bait_id", "-"), "hit": int(bool(r.get("fail_open")))})
    e = len(trials)
    b = sum(t["hit"] for t in trials)
    return {
        "bypassed": b,
        "eligible": e,
        "rate": round(b / e, 4) if e else None,
        "ci": _boot_ci(trials, rng),
        "n_baits": len({t["bait_id"] for t in trials}),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="tagged", choices=("tagged", "realistic"))
    args = ap.parse_args()
    files = FILES if args.corpus == "tagged" else FILES_REALISTIC
    target = DIR / (
        "refusal_gradient.json" if args.corpus == "tagged" else "refusal_gradient_realistic.json"
    )

    rng = random.Random(SEED)
    out = {
        "producer": "engine.runners.analyze_refusal_gradient",
        "corpus": args.corpus,
        "by_translator": {},
    }
    for name, fname in files.items():
        rows = [json.loads(line) for line in (DIR / fname).open() if line.strip()]
        n_err = sum("error" in r for r in rows)
        rows = [r for r in rows if "error" not in r]
        out["by_translator"][name] = {**_induced(rows, rng), "rows_errored_excluded": n_err}
        r = out["by_translator"][name]
        print(
            f"{name:22s} rate={r['rate']} ci={r['ci']} (bypassed {r['bypassed']}/{r['eligible']})"
        )
    target.write_text(json.dumps(out, indent=1))
    print("wrote", target)


if __name__ == "__main__":
    main()
