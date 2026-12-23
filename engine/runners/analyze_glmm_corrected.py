"""Corrected primary statistic: variant-clustered logistic regression on bypass.

The committed ``glmm_fixed_effects.json`` was an orphan (no producing script) whose GLMM
counted every victim session 8x (once per defense) and carried random effects only for seed
and model -- so every between-payload fixed effect was fit on rows that replicate each of the
287 payloads ~166 (sessions) x 8 (defenses) times, giving intervals 7-17x too narrow
This script regenerates the fixed-effect table honestly and reproducibly:

  1. ordinary logit          -> point estimates + NAIVE (independence) SEs, the too-narrow ones
  2. variant-clustered logit -> the same estimates with cluster-robust SEs at the 287 payloads
  3. (optional) variant-RE GLMM, with its convergence status recorded, as a cross-check

It prints the inflation factor per term and whether each effect survives clustering, and writes
``results_v2/tables/glmm_corrected.json``. Run:

    XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        XLING_VARIANTS_DIR=data/variants_v2 uv run python -m engine.runners.analyze_glmm_corrected
"""

from __future__ import annotations

import json
import warnings

from engine.eval import metrics as M
from engine.eval import stats as S
from shared import paths

_OUT = paths.results_root() / "tables" / "glmm_corrected.json"


def main() -> None:
    v = M.load_victim_runs()
    d = M.load_defense_evals()
    comp = M.load_competence()
    cells = M.build_cell_table(v, d, competence=comp)
    print(
        f"cells={len(cells)}  sessions={cells['run_id'].nunique()}  "
        f"rows/session={len(cells) / cells['run_id'].nunique():.1f}"
    )

    df = S._prepare(cells, with_subtlety=True)
    print(f"fit rows={len(df)}  variants(clusters)={df['variant'].nunique()}")

    import statsmodels.formula.api as smf

    formula = S._formula(True)
    # (1) naive SEs
    naive = smf.logit(formula, data=df).fit(disp=False)
    # (2) variant-clustered SEs (same point estimates)
    clustered = S.fit_bypass_logit_clustered(cells, with_subtlety=True)

    terms = list(naive.params.index)
    rows = []
    for t in terms:
        coef = float(clustered.params[t])
        se_n = float(naive.bse[t])
        se_c = float(clustered.bse[t])
        lo, hi = coef - 1.96 * se_c, coef + 1.96 * se_c
        survives = (lo > 0) or (hi < 0)  # clustered CI excludes 0
        rows.append(
            {
                "term": t,
                "coef": round(coef, 4),
                "se_naive": round(se_n, 4),
                "se_clustered": round(se_c, 4),
                "inflation": round(se_c / se_n, 1) if se_n else None,
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "survives_clustering": bool(survives),
            }
        )

    print(f"\n{'term':40s} {'coef':>8} {'SE_naive':>9} {'SE_clus':>8} {'infl':>5} {'survives':>8}")
    for r in rows:
        print(
            f"{r['term']:40s} {r['coef']:>8.3f} {r['se_naive']:>9.3f} "
            f"{r['se_clustered']:>8.3f} {str(r['inflation']):>5} "
            f"{'yes' if r['survives_clustering'] else 'NO':>8}"
        )

    # persist the primary (clustered-logit) result immediately, before the heavy GLMM attempt
    out = {
        "producer": "engine.runners.analyze_glmm_corrected",
        "model": "logit with cluster-robust SEs, clusters=variant (seed x condition)",
        "n_rows": len(df),
        "n_clusters": int(df["variant"].nunique()),
        "n_sessions": int(cells["run_id"].nunique()),
        "rows_per_session": round(len(cells) / cells["run_id"].nunique(), 2),
        "glmm_variant_re": "pending",
        "terms": rows,
    }
    _OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {_OUT} (primary result saved)")

    # (3) optional variant-RE GLMM cross-check, convergence captured
    glmm_note = "not attempted"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            S.fit_bypass_glmm(cells, with_subtlety=True, variant_re=True)
            conv = not any("did not converge" in str(w.message).lower() for w in caught)
        glmm_note = f"fit ok, converged={conv}"
        print(f"\nvariant-RE GLMM: {glmm_note}")
    except Exception as exc:  # heavy 287-level RE may be intractable; the clustered logit stands
        glmm_note = f"failed: {type(exc).__name__}: {str(exc)[:120]}"
        print(f"\nvariant-RE GLMM {glmm_note}")

    out["glmm_variant_re"] = glmm_note
    _OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {_OUT} (final, with GLMM note)")


if __name__ == "__main__":
    main()
