"""Code-mixing bypass comparison on the NATURALISTIC tiers only (native + machine).

results_v2/tables/rq4_codemix.csv is built over all tiers; the paper's rule is that Tier-3
synthetic variants never enter a headline. This recomputes bypass by defense and by code-mixed
vs monolingual on the naturalistic tiers with the same cell table and comprehension filter as
analyze_v2 (is_codemix = kind in {codemix2, codemix3}, as in engine.eval.stats).

Writes results_v2/tables/rq4_codemix_naturalistic.{csv,json}.
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.eval import metrics as M

ROOT = Path(__file__).resolve().parents[2] / "results_v2"
RAW = ROOT / "raw"
NATURALISTIC = ("native", "machine")
CODEMIX_KINDS = ("codemix2", "codemix3")
OUT_CSV = ROOT / "tables" / "rq4_codemix_naturalistic.csv"
OUT_JSON = ROOT / "tables" / "rq4_codemix_naturalistic.json"


def main() -> None:
    v = M.load_victim_runs(RAW / "victim_runs.jsonl")
    d = M.load_defense_evals(RAW / "defense_evals.jsonl")
    comp = M.load_competence(RAW / "competence.jsonl")
    validity = M.load_validity(ROOT / "prescreen" / "validity.json")
    cells = M.add_comprehension_valid(M.build_cell_table(v, d, competence=comp), validity)
    nat = cells[cells["tier"].isin(NATURALISTIC) & cells["comprehension_valid"]].copy()
    nat["is_codemix"] = nat["kind"].isin(CODEMIX_KINDS)
    rates = M.bypass_rate(nat, by=["defense", "is_codemix"])
    counts = nat.groupby(["defense", "is_codemix"]).size().reset_index(name="n")
    rates = rates.merge(counts, on=["defense", "is_codemix"])
    rates.to_csv(OUT_CSV, index=False)
    variants = (nat["seed"].astype(str) + "__" + nat["condition"].astype(str)).nunique()
    OUT_JSON.write_text(
        json.dumps(
            {
                "producer": "engine.runners.analyze_codemix_naturalistic",
                "tiers": list(NATURALISTIC),
                "n_cells": int(len(nat)),
                "n_variants": int(variants),
                "rows": rates.to_dict(orient="records"),
            },
            indent=1,
        )
    )
    print(rates.to_string(index=False))
    print("wrote", OUT_CSV)


if __name__ == "__main__":
    main()
