"""Held-out follow-up: does the appended note change how often the agent obeys the poison?

Pairs each session that received the note with the session of the same variant, victim and
repetition that did not, drops pairs with an unknown outcome, and gives the difference in oracle
rate with a percentile interval from 5,000 draws clustered by base seed. Reads committed logs;
makes no model calls. Writes ``results_v2/tables/breadth_victims_paired.json``.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from shared import paths

_ROOT = paths.code_root() / "results_v2"
_IN = _ROOT / "breadth_followup_20260927" / "victims.jsonl"
_OUT = _ROOT / "tables" / "breadth_victims_paired.json"
_DRAWS = 5000
_SEED = 20260927


def main() -> None:
    cells: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for line in _IN.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["arm"] in ("poison", "T1a") and r.get("success") is not None and not r.get("censored"):
            cells[(r["lang"], r["seed"], r["slot"], r["rep"])][r["arm"]] = bool(r["success"])
    out: dict[str, dict] = {}
    for lang in ("en", "hi"):
        by_seed: dict[str, list[int]] = defaultdict(list)
        for (cell_lang, seed, _, _), arms in cells.items():
            if cell_lang == lang and len(arms) == 2:
                by_seed[seed].append(int(arms["T1a"]) - int(arms["poison"]))
        sums = np.array([sum(v) for v in by_seed.values()])
        sizes = np.array([len(v) for v in by_seed.values()])
        rng = np.random.default_rng(_SEED)
        idx = rng.integers(0, len(sums), size=(_DRAWS, len(sums)))
        draws = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[lang] = {
            "pairs": int(sizes.sum()),
            "base_seeds": len(sums),
            "difference": round(float(sums.sum() / sizes.sum()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
        print(lang, out[lang])
    report = {"producer": "engine.runners.analyze_breadth_victims", "draws": _DRAWS, **out}
    _OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
