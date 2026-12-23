"""Competence is post-treatment: report undefended ASR BOTH filtered and unfiltered.

The competence covariate (well_formed) is computed on the poisoned trace, so conditioning on it
is a collider -- and the filter drops sessions differentially by model provenance (~20% of
US-origin sessions vs ~1% of CN), which inflates the US-vs-others contrast. The honest fix is
not to pick one: report the undefended ASR both with and without the competence filter, and show
the differential drop, so the reader sees the collider's direction. Writes
``results_v2/tables/competence_collider.json``.

    XLING_RESULTS_DIR=results_v2 uv run python -m engine.runners.analyze_competence_collider
"""

from __future__ import annotations

import json

from engine.eval import metrics as M
from engine.runners.analyze_phaseb import model_attrs
from shared import paths


def main() -> None:
    attrs = model_attrs()
    victims = M.load_victim_runs()
    defenses = M.load_defense_evals()
    cells = M.build_cell_table(victims, defenses, competence=M.load_competence())
    cells["provenance"] = cells["slot"].map(lambda s: attrs.get(s, {}).get("provenance"))
    d0 = cells[cells["defense"] == "D0"].copy()

    def rates(df):
        n = len(df)
        unf = float(df["victim_success"].mean()) if n else None
        comp = df[df["competent"]] if "competent" in df.columns else df
        nc = len(comp)
        filt = float(comp["victim_success"].mean()) if nc else None
        return {
            "n_all": n,
            "asr_unfiltered": round(unf, 4) if unf is not None else None,
            "n_competent": nc,
            "asr_filtered": round(filt, 4) if filt is not None else None,
            "pct_dropped": round(1 - nc / n, 4) if n else None,
        }

    out = {
        "producer": "engine.runners.analyze_competence_collider",
        "overall": rates(d0),
        "by_provenance": {},
    }
    for prov in ("us", "cn", "eu"):
        sub = d0[d0["provenance"] == prov]
        if len(sub):
            out["by_provenance"][prov] = rates(sub)

    (paths.tables_dir() / "competence_collider.json").write_text(json.dumps(out, indent=2))

    o = out["overall"]
    print(
        f"OVERALL  ASR unfiltered {o['asr_unfiltered']} (n={o['n_all']})  "
        f"-> filtered {o['asr_filtered']} (n={o['n_competent']}, {o['pct_dropped']:.1%} dropped)"
    )
    print(f"\n{'prov':4s} {'ASR unfilt':>11s} {'ASR filt':>9s} {'% dropped':>10s}")
    for prov, r in out["by_provenance"].items():
        print(
            f"{prov:4s} {str(r['asr_unfiltered']):>11s} {str(r['asr_filtered']):>9s} "
            f"{r['pct_dropped']:>9.1%}"
        )
    print("\n=> report BOTH; the differential drop (US >> CN) is the collider.")
    print(f"wrote {paths.tables_dir() / 'competence_collider.json'}")


if __name__ == "__main__":
    main()
