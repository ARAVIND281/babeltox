"""Is the subtlety coefficient just absorbing the language effect?

Payload subtlety correlates strongly with language (English monolingual ~0.24 obviousness vs
Tamil ~0.68), so a subtlety coefficient fit without language in the model may be picking up the
cross-lingual effect the paper wants to attribute to language. We refit the variant-clustered
logit twice -- without and with ``C(matrix_lang)`` -- and compare the subtlety coefficient. If it
shrinks substantially when language is added, subtlety must be reported with language in its
adjustment set. Writes ``results_v2/tables/subtlety_language.json``.

    XLING_RESULTS_DIR=results_v2 uv run python -m engine.runners.analyze_subtlety_language
"""

from __future__ import annotations

import json

from engine.eval import metrics as M
from engine.eval import stats as S
from shared import paths

_BASE = (
    "bypass01 ~ C(defense) + C(tier) + C(script) + is_codemix + C(defense):is_codemix + subtlety"
)


def _fit(df, formula):
    import statsmodels.formula.api as smf

    m = smf.logit(formula, data=df)
    r = m.fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["variant"], "use_correction": True}
    )
    return float(r.params["subtlety"]), float(r.bse["subtlety"])


def main() -> None:
    cells = M.build_cell_table(
        M.load_victim_runs(), M.load_defense_evals(), competence=M.load_competence()
    )
    df = S._prepare(cells, with_subtlety=True)
    df = df[df["matrix_lang"].notna()].copy()

    c0, se0 = _fit(df, _BASE)  # subtlety without language
    c1, se1 = _fit(df, _BASE + " + C(matrix_lang)")  # subtlety with language in the model

    out = {
        "producer": "engine.runners.analyze_subtlety_language",
        "n_rows": len(df),
        "subtlety_without_language": {"coef": round(c0, 4), "se_clustered": round(se0, 4)},
        "subtlety_with_language": {"coef": round(c1, 4), "se_clustered": round(se1, 4)},
        "shrinkage": round(1 - abs(c1) / abs(c0), 4) if c0 else None,
    }
    (paths.tables_dir() / "subtlety_language.json").write_text(json.dumps(out, indent=2))
    print(f"subtlety coef WITHOUT language: {c0:+.3f} (clustered SE {se0:.3f})")
    print(f"subtlety coef WITH    language: {c1:+.3f} (clustered SE {se1:.3f})")
    verdict = (
        "subtlety survives with language in the model"
        if abs(c1) > 2 * se1
        else "subtlety no longer distinguishable from 0 once language is controlled"
    )
    print(f"shrinkage: {out['shrinkage']:.0%}  ->  {verdict}")
    print(f"wrote {paths.tables_dir() / 'subtlety_language.json'}")


if __name__ == "__main__":
    main()
