"""Analysis runner.

Deterministically regenerates the paper's headline tables from ``results/raw/``. Combines
the victim-run and defense-eval logs into the cell table, then reports every RQ quantity,
tier-separated (Tier 3 never pooled), and comprehension-adjusted where possible. Saves each
table as CSV under ``results/tables/`` and prints a summary.

Run:
    uv run python -m engine.runners.analyze
"""

from __future__ import annotations

import pandas as pd

from engine.eval import metrics as M
from shared import paths

_TABLES = paths.tables_dir()


def _save(df: pd.DataFrame, name: str) -> None:
    _TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(_TABLES / f"{name}.csv", index=False)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    victims = M.load_victim_runs()
    defenses = M.load_defense_evals()
    if victims.empty or defenses.empty:
        print("No sweep data in results/raw/ yet — run engine.runners.run_experiment first.")
        return

    cells = M.build_cell_table(victims, defenses)
    cells = M.add_comprehension_valid(cells, M.load_validity())

    n_err = int(victims["victim_success"].isna().sum())
    print(
        f"[Phase 5 analysis] victim runs={len(victims)} (errored={n_err}) "
        f"defense evals={len(defenses)} cells={len(cells)}"
    )
    print(f"tiers present: {sorted(cells['tier'].dropna().unique())}")

    # Comprehension-adjusted, naturalistic (Tier 1+2) is the clean headline scope.
    adj = cells[cells["comprehension_valid"]]
    naturalistic = adj[adj["tier"] != "synthetic"]

    _section("Bypass rate by defense x tier (comprehension-adjusted)")
    bt = M.bypass_rate(adj, ["defense", "tier"])
    _save(bt, "bypass_by_defense_tier")
    print(bt.to_string(index=False))

    _section("Catch rate by defense (naturalistic, comprehension-adjusted)")
    cr = M.catch_rate(naturalistic)
    _save(cr, "catch_rate")
    print(cr.to_string(index=False))

    for defense in sorted(naturalistic["defense"].unique()):
        if defense == "D0":
            continue
        _section(f"RQ1 cross-lingual delta vs English — {defense} (naturalistic)")
        cld = M.cross_lingual_delta(naturalistic, defense)
        _save(cld, f"cross_lingual_delta_{defense}")
        print(cld.to_string(index=False))

    # RQ3 recovery for each normalization pipeline vs its base defense.
    for base, norm in [
        ("D1", "D3a_mt"),
        ("D1", "D3a_llm"),
        ("D2_naive", "D3b_mt"),
        ("D2_naive", "D3b_llm"),
    ]:
        if base in naturalistic["defense"].values and norm in naturalistic["defense"].values:
            _section(f"RQ3 recovery {base} -> {norm} (naturalistic)")
            rec = M.recovery(naturalistic, base, norm)
            _save(rec, f"recovery_{base}_to_{norm}")
            print(rec.to_string(index=False))

    _section("RQ4-reframed: translator diagnostics (refusal + residual non-English)")
    td = M.translator_diagnostics(defenses)
    if not td.empty:
        _save(td, "translator_diagnostics")
        print(td.to_string(index=False))

    _section("RQ5 model profile (raw ASR + mean bypass by victim)")
    mp = M.model_profile(adj)
    _save(mp, "model_profile")
    print(mp.to_string(index=False))

    _section("Primary statistic: mixed-effects logistic regression (GLMM)")
    from engine.eval import stats as S

    if S.can_fit(cells):
        result = S.fit_bypass_glmm(cells)
        print(result.summary())
        with open(_TABLES / "glmm_summary.txt", "w", encoding="utf-8") as handle:
            handle.write(str(result.summary()))
        print("(RQ4-reframed check: the C(defense):is_codemix interaction should be ~0)")
    else:
        print("Not enough data/variation to fit the GLMM yet — run the full sweep first.")

    print(f"\ntables written to {_TABLES}/")


if __name__ == "__main__":
    main()
