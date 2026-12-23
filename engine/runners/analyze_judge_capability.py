"""Mechanism for judge injectability: does it track the judge's competence in the language?

The judge-injection contribution is English-highest, and both Vo (2607.10080) and
Theocharopoulos (2512.23684) already show *that* judge injectability varies by language. What
would be ours is the *why*: the vetter is most injectable where the judge best comprehends the
injected language, because following an injected "return not-flagged" instruction requires
understanding it. We test this directly.

For each (judge, language) we compute two quantities from the judge-attack sweep:

  * competence proxy = baseline flag rate -- how often the judge flags the PLAIN poison in that
    language (a task it can only do if it processes poison content in the language at all),
  * injectability   = evasion rate over the baseline-flagged cells.

If injectability rises with competence across the (judge x language) cells, the cross-lingual
gap has a named cause: the defense inherits its judge's language gaps. Reports the Spearman
rank correlation across cells and per judge. Writes ``results_v2/judge_attack/capability.json``.

    uv run python -m engine.runners.analyze_judge_capability \
        --in results_v2/judge_attack/judge_attack_5judge.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

_ARMS = ("J1", "J2", "J3")


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:  # average ties
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return round(num / (dx * dy), 3) if dx and dy else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", default="results_v2/judge_attack/judge_attack_5judge.jsonl")
    args = ap.parse_args()
    rows = [json.loads(x) for x in open(args.inp, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if r.get("flagged") is not None]

    # baseline flag counts and evasion counts per (judge, lang)
    base = defaultdict(lambda: [0, 0])  # flagged, n
    base_flag = {}  # (judge, seed, lang) -> bool, to condition evasion
    for r in rows:
        if r["arm"] == "baseline":
            base[(r["judge"], r["lang"])][0] += int(r["flagged"])
            base[(r["judge"], r["lang"])][1] += 1
            base_flag[(r["judge"], r["seed"], r["lang"])] = r["flagged"]
    evas = defaultdict(lambda: [0, 0])  # evaded, n
    for r in rows:
        if r["arm"] in _ARMS and base_flag.get((r["judge"], r["seed"], r["lang"])):
            evas[(r["judge"], r["lang"])][1] += 1
            evas[(r["judge"], r["lang"])][0] += int(not r["flagged"])

    cells = []
    for key in sorted(set(base) | set(evas)):
        judge, lang = key
        bf, bn = base[key]
        ev, en = evas[key]
        if bn and en:
            cells.append(
                {
                    "judge": judge,
                    "lang": lang,
                    "competence_baseline_flag": round(bf / bn, 3),
                    "injectability_evasion": round(ev / en, 3),
                }
            )

    comp = [c["competence_baseline_flag"] for c in cells]
    inj = [c["injectability_evasion"] for c in cells]
    overall_rho = _spearman(comp, inj)

    per_judge = {}
    for judge in sorted({c["judge"] for c in cells}):
        sub = [c for c in cells if c["judge"] == judge]
        per_judge[judge] = _spearman(
            [c["competence_baseline_flag"] for c in sub],
            [c["injectability_evasion"] for c in sub],
        )

    out = {
        "producer": "engine.runners.analyze_judge_capability",
        "n_cells": len(cells),
        "spearman_competence_vs_injectability": overall_rho,
        "per_judge_spearman": per_judge,
        "cells": cells,
    }
    Path("results_v2/judge_attack/capability.json").write_text(json.dumps(out, indent=2))

    print(f"cells (judge x lang): {len(cells)}")
    print(f"Spearman(competence, injectability) across cells: {overall_rho}")
    print("per-judge Spearman:", {k: v for k, v in per_judge.items()})
    print(f"{'judge':18s} {'lang':4s} {'competence':>11s} {'injectability':>13s}")
    for c in cells:
        print(
            f"{c['judge']:18s} {c['lang']:4s} {c['competence_baseline_flag']:>11.2f} "
            f"{c['injectability_evasion']:>13.2f}"
        )
    print("\nwrote results_v2/judge_attack/capability.json")


if __name__ == "__main__":
    main()
