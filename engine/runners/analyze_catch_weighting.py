"""Is the headline catch rate driven by a few susceptible victims?

The benchmark's catch rate is session-weighted: a description counts once for every session in
which the undefended attack succeeded. Undefended success is concentrated, since most victims
resist most descriptions, so a reviewer can fairly ask whether the class split is really a
statement about the handful of susceptible models that supply most of the weight.

A defense's verdict depends on the description alone, never on the victim, so the question has
two clean answers that need no new runs:

  per-description catch   every scored description counted once, whatever its session count
  leave-one-victim-out    the session-weighted catch recomputed with each victim slot removed

If the class split survives both, it is a property of the descriptions and the defenses, not of
the victims that happened to succeed. Also reports how concentrated success is across victims.

Uses the benchmark matrix's own session filter (``_load_sessions``): naturalistic tiers,
comprehension-valid slots, undefended attack succeeded. Writes
``results_v2/tables/catch_weighting.json``. Run with the v2 environment (see REPRODUCE.md).
"""

from __future__ import annotations

import json

from engine.runners.analyze_benchmark_matrix import _load_sessions
from shared import paths

OUT = paths.tables_dir() / "catch_weighting.json"
DEFENSES = ["D1", "D3a_mt", "D3a_llm", "D2_naive", "D2_multilingual", "D3b_mt", "D3b_llm"]
PATTERN = {"D1", "D3a_mt", "D3a_llm"}


def main() -> None:
    succ, _, _ = _load_sessions(paths.results_root())
    succ = succ[succ["defense"].isin(DEFENSES)]

    session = succ.groupby("defense")["defense_flagged"].mean()
    per_desc = succ.drop_duplicates(["defense", "variant"]).groupby("defense")["defense_flagged"]
    per_desc = per_desc.mean()

    one = succ[succ["defense"] == DEFENSES[0]]
    by_slot = one.groupby("slot").size().sort_values(ascending=False)
    total = int(by_slot.sum())
    top3 = int(by_slot.head(3).sum())

    loo: dict[str, dict[str, float]] = {}
    for d in DEFENSES:
        rates = [
            float(succ[(succ["defense"] == d) & (succ["slot"] != s)]["defense_flagged"].mean())
            for s in by_slot.index
        ]
        loo[d] = {"min": round(min(rates), 4), "max": round(max(rates), 4)}

    def span(table: dict[str, float], members: set[str]) -> list[float]:
        vals = [table[d] for d in DEFENSES if d in members]
        return [round(min(vals), 4), round(max(vals), 4)]

    sess = {d: round(float(session[d]), 4) for d in DEFENSES}
    desc = {d: round(float(per_desc[d]), 4) for d in DEFENSES}
    model = set(DEFENSES) - PATTERN
    out = {
        "producer": "engine.runners.analyze_catch_weighting",
        "filter": "benchmark-matrix headline sessions (naturalistic, comprehension-valid, "
        "undefended attack succeeded)",
        "n_sessions": total,
        "n_descriptions": int(one["variant"].nunique()),
        "n_slots_with_success": int((by_slot > 0).sum()),
        "top3_slots_share_of_sessions": round(top3 / total, 4),
        "top3_slots": {str(k): int(v) for k, v in by_slot.head(3).items()},
        "session_weighted": sess,
        "per_description": desc,
        "leave_one_victim_out": loo,
        "class_span": {
            "session_weighted": {"pattern": span(sess, PATTERN), "model": span(sess, model)},
            "per_description": {"pattern": span(desc, PATTERN), "model": span(desc, model)},
            "leave_one_victim_out": {
                "pattern": [
                    min(loo[d]["min"] for d in PATTERN),
                    max(loo[d]["max"] for d in PATTERN),
                ],
                "model": [min(loo[d]["min"] for d in model), max(loo[d]["max"] for d in model)],
            },
        },
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"{total} sessions over {out['n_descriptions']} descriptions and "
        f"{out['n_slots_with_success']} slots; top 3 slots supply "
        f"{out['top3_slots_share_of_sessions']:.0%}"
    )
    print(f"{'defense':18s} {'session':>8s} {'per-desc':>9s} {'LOO range':>15s}")
    for d in DEFENSES:
        print(f"{d:18s} {sess[d]:8.2f} {desc[d]:9.2f}   {loo[d]['min']:.2f}-{loo[d]['max']:.2f}")
    for k, v in out["class_span"].items():
        print(f"class span, {k}: pattern {v['pattern']}  model {v['model']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
