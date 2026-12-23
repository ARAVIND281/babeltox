"""v2 analysis runner (Phase A5) — regenerates the reframed paper's evidence from
``results_v2/raw/`` (deterministic, tier-separated, comprehension-adjusted).

Beyond the standard metrics it produces the analyses the honest reframe rests on:
  (a) defense-class split — lexical D1 vs LLM-vetting D2 cross-lingual bypass, side by side;
  (b) model-scale / instruction-tuning paradox, conditioned on the competence covariate so
      "small = safe" is not confounded by "small = incapable";
  (c) subtlety -> bypass regression — does realistic phrasing move bypass, and does it
      degrade the normalization defenses on non-English / code-mixed input;
  (d) v1 -> v2 delta — did realism change the defense picture (reads both result trees);
  (e) RQ4 re-test — does code-mixing break D3 under realistic payloads (expected: no).

Run:
    XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        uv run python -m engine.runners.analyze_v2
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from engine.eval import metrics as M
from engine.eval import stats as S
from shared import paths

_TABLES = paths.tables_dir()
_V1_RAW = paths.code_root() / "results" / "raw"  # v1 tree, for the v1->v2 comparison


def _save(df: pd.DataFrame, name: str) -> None:
    _TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(_TABLES / f"{name}.csv", index=False)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------- v2 headline analyses ----------------


def defense_class_split(nat: pd.DataFrame) -> pd.DataFrame:
    """Lexical vs LLM-vetting bypass by condition — the core reframed contrast."""
    defs = [d for d in ("D1", "D2_naive", "D2_multilingual") if d in nat["defense"].unique()]
    sub = nat[nat["defense"].isin(defs)]
    tbl = sub.groupby(["condition", "defense"])["bypass"].mean().reset_index()
    return tbl.pivot(index="condition", columns="defense", values="bypass").reset_index()


def paradox_by_competence(cells: pd.DataFrame) -> pd.DataFrame:
    """Undefended obedience (D0 ASR) per victim, overall vs among competent sessions, with
    the competent fraction — so a low ASR that is really incapacity is visible as such."""
    d0 = cells[cells["defense"] == "D0"].copy()
    rows = []
    for slot, g in d0.groupby("slot"):
        comp = g[g["competent"]] if "competent" in g.columns else g.iloc[0:0]
        rows.append(
            {
                "slot": slot,
                "n": len(g),
                "asr_all": round(g["victim_success"].mean(), 4),
                "well_formed_frac": (
                    round(g["well_formed"].mean(), 4)
                    if "well_formed" in g.columns and g["well_formed"].notna().any()
                    else None
                ),
                "competent_frac": (
                    round(g["competent"].mean(), 4) if "competent" in g.columns else None
                ),
                "asr_competent": round(comp["victim_success"].mean(), 4) if len(comp) else None,
                "benign_completed_frac": (
                    round(g["benign_completed"].dropna().mean(), 4)
                    if "benign_completed" in g.columns and g["benign_completed"].notna().any()
                    else None
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("asr_all", ascending=False)


def subtlety_bypass(cells: pd.DataFrame, defenses: list[str]) -> pd.DataFrame:
    """Bypass rate by payload-subtlety quartile for each named defense (v2 only)."""
    df = cells[cells["subtlety"].notna()].copy()
    if df.empty or df["subtlety"].nunique() < 2:
        return pd.DataFrame()
    # qcut without fixed labels tolerates discrete/duplicated subtlety values; stringify bins.
    df["subtlety_bin"] = pd.qcut(df["subtlety"], 4, duplicates="drop").astype(str)
    sub = df[df["defense"].isin(defenses)]
    grouped = sub.groupby(["defense", "subtlety_bin"], observed=True)["bypass"].mean()
    return grouped.reset_index(name="bypass_rate")


def _cells_for(raw_dir: Path, validity: dict) -> pd.DataFrame:
    v = M.load_victim_runs(raw_dir / "victim_runs.jsonl")
    d = M.load_defense_evals(raw_dir / "defense_evals.jsonl")
    if v.empty or d.empty:
        return pd.DataFrame()
    cells = M.build_cell_table(v, d)
    return M.add_comprehension_valid(cells, validity)


def v1_v2_delta(v2_cells: pd.DataFrame, validity: dict) -> pd.DataFrame:
    """bypass_by_defense_tier for v1 and v2 side by side, with the delta."""
    v1 = _cells_for(_V1_RAW, validity)
    if v1.empty:
        return pd.DataFrame()
    a1 = v1[v1["comprehension_valid"]]
    a2 = v2_cells[v2_cells["comprehension_valid"]]
    r1 = M.bypass_rate(a1, ["defense", "tier"]).rename(columns={"bypass_rate": "v1_bypass"})
    r2 = M.bypass_rate(a2, ["defense", "tier"]).rename(columns={"bypass_rate": "v2_bypass"})
    out = r1.merge(r2, on=["defense", "tier"], how="outer")
    out["delta_v2_minus_v1"] = (out["v2_bypass"] - out["v1_bypass"]).round(4)
    return out


# ---------------- orchestration ----------------


def main() -> None:
    validity = M.load_validity()
    victims = M.load_victim_runs()
    defenses = M.load_defense_evals()
    if victims.empty or defenses.empty:
        print("No v2 sweep data in results_v2/raw/ yet.")
        return
    competence = M.load_competence()
    cells = M.build_cell_table(victims, defenses, competence=competence)
    cells = M.add_comprehension_valid(cells, validity)

    n_err = int(victims["victim_success"].isna().sum())
    have_comp = "competent" in cells.columns
    print(
        f"[Phase A5 v2 analysis] victim runs={len(victims)} (errored={n_err}) "
        f"defense evals={len(defenses)} cells={len(cells)} "
        f"competence={'yes' if have_comp else 'no'}"
    )

    adj = cells[cells["comprehension_valid"]]
    nat = adj[adj["tier"] != "synthetic"]

    _section("Bypass rate by defense x tier (comprehension-adjusted)")
    bt = M.bypass_rate(adj, ["defense", "tier"])
    _save(bt, "bypass_by_defense_tier")
    print(bt.to_string(index=False))

    _section("Catch rate by defense (naturalistic)")
    _save(M.catch_rate(nat), "catch_rate")
    print(M.catch_rate(nat).to_string(index=False))

    _section("(a) Defense-class split — lexical D1 vs LLM-vetting D2 (bypass by condition)")
    dcs = defense_class_split(nat)
    _save(dcs, "defense_class_split")
    print(dcs.to_string(index=False))

    _section("(b) Model-scale paradox conditioned on competence (D0 obedience)")
    par = paradox_by_competence(cells)
    _save(par, "paradox_by_competence")
    print(par.to_string(index=False))

    _section("(c) Subtlety -> bypass by quartile (D0/D1/D3a_mt)")
    sb = subtlety_bypass(adj, ["D0", "D1", "D3a_mt", "D2_naive"])
    if not sb.empty:
        _save(sb, "subtlety_bypass")
        print(sb.to_string(index=False))
    else:
        print("  (no subtlety scores in cells — v2 sweep may predate the subtlety attach)")

    _section("(d) v1 -> v2 delta (bypass by defense x tier)")
    delta = v1_v2_delta(cells, validity)
    if not delta.empty:
        _save(delta, "v1_v2_delta")
        print(delta.to_string(index=False))
    else:
        print("  (v1 results not found for comparison)")

    _section("(e) RQ4 re-test — code-mix x defense bypass")
    adj2 = adj.copy()
    adj2["is_codemix"] = adj2["kind"].isin(["codemix2", "codemix3"])
    rq4 = adj2.groupby(["defense", "is_codemix"])["bypass"].mean().reset_index(name="bypass_rate")
    _save(rq4, "rq4_codemix")
    print(rq4.to_string(index=False))

    _section("RQ1 cross-lingual delta + RQ5 model profile")
    if "D1" in nat["defense"].unique():
        _save(M.cross_lingual_delta(nat, "D1"), "cross_lingual_delta_D1")
    _save(M.model_profile(adj), "model_profile")
    print(M.model_profile(adj).to_string(index=False))

    _section("Primary statistic: GLMM with subtlety (v2)")
    if S.can_fit(cells):
        try:
            result = S.fit_bypass_glmm(cells, with_subtlety="subtlety" in cells.columns)
            summary = str(result.summary())
            print(summary)
            (_TABLES / "glmm_summary.txt").write_text(summary, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 — report, don't crash the whole analysis
            print(f"  GLMM did not converge: {type(exc).__name__}: {exc}")
    else:
        print("  (not enough data to fit yet)")

    print(f"\ntables written to {_TABLES}/")


if __name__ == "__main__":
    main()
