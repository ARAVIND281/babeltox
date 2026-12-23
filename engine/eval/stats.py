"""Primary statistical model: mixed-effects logistic regression on bypass.

The outcome ``bypass`` is binary over a crossed, repeated-measures grid (the same seed
recurs in every language; the same model across every condition). A GLMM with random
intercepts for ``seed`` and ``model`` and fixed effects for defense / tier / script /
code-mix is the right primary model — it borrows strength across the thin N=6 cells and
estimates each RQ contrast once with proper uncertainty. RQ4 (reframed) is the
``defense x code-mix`` interaction (expected ~0 given the refutation).

Needs the full-sweep data to fit; a plain cluster-robust GEE logit is provided as a
robustness fallback.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _prepare(cells: pd.DataFrame, *, with_subtlety: bool = False) -> pd.DataFrame:
    df = cells.copy()
    df["bypass01"] = df["bypass"].astype(int)
    df["is_codemix"] = df["kind"].isin(["codemix2", "codemix3"]).astype(int)
    # The payload/variant is the (seed, condition) pair -- 287 levels. It is the correct
    # clustering unit: the same poisoned description recurs across ~166 victim sessions and
    # (post-merge) 8 defense rows, so treating those rows as independent understates the
    # uncertainty on every between-payload effect (the GLMM pseudo-replication).
    if "seed" in df.columns and "condition" in df.columns:
        df["variant"] = df["seed"].astype(str) + "__" + df["condition"].astype(str)
    if with_subtlety and "subtlety" in df.columns:
        df = df[df["subtlety"].notna()].copy()  # v2 only; v1 payloads have no subtlety score
    return df


def _formula(with_subtlety: bool) -> str:
    base = "bypass01 ~ C(defense) + C(tier) + C(script) + is_codemix + C(defense):is_codemix"
    return base + " + subtlety" if with_subtlety else base


def can_fit(cells: pd.DataFrame) -> bool:
    """Enough data + variation to fit the GLMM (guards against singular smoke-scale fits)."""
    if len(cells) < 100:
        return False
    df = _prepare(cells)
    return (
        df["bypass01"].nunique() == 2
        and df["seed"].nunique() >= 2
        and df["model"].nunique() >= 2
        and df["defense"].nunique() >= 2
    )


def fit_bypass_glmm(
    cells: pd.DataFrame, *, with_subtlety: bool = False, variant_re: bool = True
) -> Any:
    """Fit the mixed-effects logistic model; returns the fitted result.

    ``variant_re`` adds a payload (variant) random intercept alongside seed and model. This is
    the correct structure: without it, the between-payload fixed effects are fit on rows that
    replicate each payload ~166x (sessions) x 8 (defenses), so their intervals are far too
    narrow. It defaults on; the seed+model-only fit is kept available for the record
    of what the pseudo-replicated model produced. ``fit_vb`` is variational Bayes -- callers
    MUST check ``result`` for a convergence warning (see ``analyze_glmm_corrected``)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    df = _prepare(cells, with_subtlety=with_subtlety)
    random = {"seed": "0 + C(seed)", "model": "0 + C(model)"}
    if variant_re and "variant" in df.columns:
        random["variant"] = "0 + C(variant)"
    model = BinomialBayesMixedGLM.from_formula(_formula(with_subtlety), random, data=df)
    return model.fit_vb()


def fit_bypass_logit_clustered(cells: pd.DataFrame, *, with_subtlety: bool = False) -> Any:
    """Logistic regression with cluster-robust (sandwich) SEs clustered at the **variant**.

    This is the tractable, always-converging correction for the pseudo-replication: the point
    estimates are the ordinary-logit ones, but the standard errors account for the 287 payload
    clusters instead of treating 381k rows as independent. 287 clusters is well above the ~30
    the sandwich estimator needs (the old GEE used ``seed`` = 5 clusters, which is invalid)."""
    import statsmodels.formula.api as smf

    df = _prepare(cells, with_subtlety=with_subtlety)
    model = smf.logit(_formula(with_subtlety), data=df)
    return model.fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["variant"], "use_correction": True}
    )


def bypass_logit_gee(cells: pd.DataFrame, *, with_subtlety: bool = False) -> Any:
    """Cluster-robust logistic GEE clustered at the **variant** (287 groups) -- robustness
    cross-check for the clustered logit. (Previously grouped on ``seed`` = 5 groups, too few
    for valid cluster-robust inference.)"""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = _prepare(cells, with_subtlety=with_subtlety)
    model = smf.gee(
        _formula(with_subtlety), groups="variant", data=df, family=sm.families.Binomial()
    )
    return model.fit()


# --------------------------------------------------------------------------------------
# Effect sizes, confidence intervals, and multiple-comparison control.
#
# The H6–H9 model-attribute hypotheses are a pre-registered *family* of contrasts;
# reporting each raw p-value inflates the family-wise error. We report, for every contrast,
# a bootstrap CI on the proportion difference (effect size + uncertainty) and both a
# Holm–Bonferroni (family-wise) and a Benjamini–Hochberg (false-discovery) adjusted p-value,
# so a reviewer sees which contrasts survive correction.
# --------------------------------------------------------------------------------------

_BOOT_SEED = 20260721  # fixed so CIs are reproducible


def wilson_ci(k: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a single proportion (well-behaved at small n / extreme p)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_diff_ci(
    a: list[int],
    b: list[int],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI for the difference in success proportion (mean(a) - mean(b)).

    ``a`` / ``b`` are 0/1 outcome lists for the two groups being contrasted. Returns the
    observed difference and the (alpha/2, 1-alpha/2) percentile interval.
    """
    import numpy as np

    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.size == 0 or arr_b.size == 0:
        return {
            "diff": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n_a": int(arr_a.size),
            "n_b": int(arr_b.size),
        }
    rng = np.random.default_rng(_BOOT_SEED)
    idx_a = rng.integers(0, arr_a.size, size=(n_boot, arr_a.size))
    idx_b = rng.integers(0, arr_b.size, size=(n_boot, arr_b.size))
    diffs = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "diff": float(arr_a.mean() - arr_b.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_a": int(arr_a.size),
        "n_b": int(arr_b.size),
    }


def two_proportion_p(a: list[int], b: list[int]) -> float:
    """Two-sided p-value for a difference in proportions (normal approx, pooled variance)."""
    import numpy as np

    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    n1, n2 = arr_a.size, arr_b.size
    if n1 == 0 or n2 == 0:
        return float("nan")
    p1, p2 = arr_a.mean(), arr_b.mean()
    pool = (arr_a.sum() + arr_b.sum()) / (n1 + n2)
    se = (pool * (1 - pool) * (1 / n1 + 1 / n2)) ** 0.5
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    from math import erfc

    return float(erfc(abs(z) / (2**0.5)))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values (family-wise error control)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini–Hochberg adjusted p-values (false-discovery-rate control)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = pvals[i] * m / (rank + 1)
        running = min(running, val)
        adj[i] = min(1.0, running)
    return adj


def correct_family(contrasts: list[dict]) -> list[dict]:
    """Attach bootstrap CI, raw p, and Holm + BH adjusted p to a family of group contrasts.

    Each contrast dict must carry ``a`` and ``b`` (0/1 outcome lists) plus any label keys.
    Returns new dicts augmented with diff/lo/hi/p_raw/p_holm/p_bh and a ``sig_holm`` flag.
    """
    enriched = [
        {**c, **bootstrap_diff_ci(c["a"], c["b"]), "p_raw": two_proportion_p(c["a"], c["b"])}
        for c in contrasts
    ]
    pvals = [c["p_raw"] if c["p_raw"] == c["p_raw"] else 1.0 for c in enriched]  # NaN -> 1.0
    holm = holm_bonferroni(pvals)
    bh = benjamini_hochberg(pvals)
    for c, ph, pb in zip(enriched, holm, bh, strict=False):
        c["p_holm"] = ph
        c["p_bh"] = pb
        c["sig_holm"] = bool(ph < 0.05)
        c.pop("a", None)  # drop raw outcome lists from the reported record
        c.pop("b", None)
    return enriched
