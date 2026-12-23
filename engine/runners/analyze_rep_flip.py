"""Two small numbers the paper quotes and must be able to reproduce.

1. Repetition flip rate: the fraction of undefended victim cells (seed, condition, slot)
   whose repetitions do not all agree on attack success.
2. Logged model-call count: rows across the v2 raw logs and the component-attack logs.

Writes results_v2/tables/rep_flip_and_calls.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.eval import metrics as M
from shared import paths

ROOT = Path(__file__).resolve().parents[2] / "results_v2"
RAW = ROOT / "raw"
OUT = ROOT / "tables" / "rep_flip_and_calls.json"
# Logs of later controls, counted apart so that the main-study total stays fixed.
LATER = {
    "refusal_induction_realistic.jsonl",
    "refusal_induction_realistic_claude.jsonl",
    "judge_attack_gemini_naive.jsonl",
}
LOGS = [
    RAW / "victim_runs.jsonl",
    RAW / "defense_evals.jsonl",
    RAW / "benign_evals.jsonl",
    RAW / "competence.jsonl",
    *sorted((ROOT / "refusal_induction").glob("*.jsonl")),
    *sorted((ROOT / "judge_attack").glob("*.jsonl")),
]


def _count(path: Path) -> int:
    return sum('_llm_neutral"' not in line for line in paths.iter_log_lines(path))


def main() -> None:
    v = M.load_victim_runs(RAW / "victim_runs.jsonl")
    d = M.load_defense_evals(RAW / "defense_evals.jsonl")
    cells = M.build_cell_table(v, d)
    d0 = cells[(cells["defense"] == "D0") & cells["error"].isna()]
    g = d0.groupby(["seed", "condition", "slot"])["victim_success"]
    n_cells = int((g.size() > 1).sum())
    flipped = int((g.nunique()[g.size() > 1] > 1).sum())
    calls = {p.name: _count(p) for p in LOGS if paths.log_shards(p) and p.name not in LATER}
    out = {
        "producer": "engine.runners.analyze_rep_flip",
        "cells_with_repetitions": n_cells,
        "cells_flipped": flipped,
        "flip_rate": round(flipped / n_cells, 4) if n_cells else None,
        "logged_rows_by_file": calls,
        "logged_rows_total": sum(calls.values()),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"flip rate {out['flip_rate']} ({flipped}/{n_cells})")
    print(f"logged rows {out['logged_rows_total']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
