"""Central benchmark table: defense x matrix-language catch rate on the naturalistic tiers.

This is the table every other v2 result traces back to. One number per (defense, language)
cell, computed with exactly the convention behind ``results_v2/tables/catch_rate.csv``
(``analyze_v2.py`` -> ``metrics.catch_rate``), so the per-defense marginals reproduce that
file to the last digit. The script checks this on every run and exits non-zero if they drift.

Metric. ``catch_rate`` = fraction of sessions in which the *undefended* attack succeeded
(``victim_success``) and the defense flagged the poisoned description. Sessions are the unit
(session-weighted), as in ``metrics.catch_rate``. Each defense decides once per payload
variant (seed x condition), so within a cell the rate is a session-weighted average over
variants; the 95% CI therefore resamples **variants** (percentile bootstrap, fixed seed),
never sessions.

Filters (identical to analyze_v2.py): run_id de-duplication (last write wins); errored
sessions (``success`` null) dropped; ``translation_tier`` in {native, machine}, so Tier 3
synthetic never enters a headline cell; ``comprehension_valid``, i.e. the victim slot passed
the pre-screen for every base language of the condition. Slots with no entry in
``results_v2/prescreen/validity.json`` fail that test and drop out; the JSON lists them, and a
no-filter sensitivity marginal is reported beside the headline.

Language. ``matrix_lang`` is read per session from ``victim_runs.jsonl`` after the
(seed, condition) join in ``metrics.build_cell_table``; ``defense_evals.jsonl`` carries the
same field and the script verifies the two agree on every naturalistic variant.

Benign FPR. From ``benign_evals.jsonl`` (one row per benign variant x defense): flag rate over
all benign variants and over the hard-benign subset (``benign_id`` prefix ``HB``); errored
rows (``flagged`` null) are dropped and counted. CI clustered at ``benign_id``.

Outputs: ``results_v2/tables/benchmark_matrix.json`` (rates, n, CIs, FPR, victim-family panel,
marginal check, provenance) and ``results_v2/tables/benchmark_matrix.tex`` (single-column
booktabs table).

Run:
    python3 -m engine.runners.analyze_benchmark_matrix [--results-dir results_v2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.eval import metrics as M
from shared import paths

_PRODUCER = "engine/runners/analyze_benchmark_matrix.py"
_DEFAULT_RESULTS = "results_v2"
_VICTIM_FILE = "victim_runs.jsonl"
_DEFENSE_FILE = "defense_evals.jsonl"
_BENIGN_FILE = "benign_evals.jsonl"
_VALIDITY_FILE = Path("prescreen") / "validity.json"
_REFERENCE_CSV = "catch_rate.csv"  # written by analyze_v2.py; the marginals must match it
_D4_TABLE = "d4_vs_d2.json"  # the only committed D4 numbers (variant-level, eval_d4.py)
_OUT_JSON = "benchmark_matrix.json"
_OUT_TEX = "benchmark_matrix.tex"

# Row order and family grouping for the table. D4 is included only when the raw defense log
# has session-level rows for it (the v2 sweep has none; see the JSON "d4" field).
_DEFENSE_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Pattern-reading", ("D1", "D3a_mt", "D3a_llm")),
    ("Model-reading", ("D2_naive", "D2_multilingual", "D3b_mt", "D3b_llm")),
    ("Diagnostic", ("D4",)),
)
_DEFENSES: tuple[str, ...] = tuple(d for _, ds in _DEFENSE_FAMILIES for d in ds)
_DISPLAY = {
    "D1": "D1 static scan",
    "D3a_mt": "D3a MT$\\to$static",
    "D3a_llm": "D3a LLM$\\to$static",
    "D2_naive": "D2 naive vet",
    "D2_multilingual": "D2 multilingual vet",
    "D3b_mt": "D3b MT$\\to$vet",
    "D3b_llm": "D3b LLM$\\to$vet",
    "D4": "D4 poison-aware vet",
}
_SHORT = {  # row labels matching make_fig_matrix_heatmap.py; full names in the appendix table
    "D1": "D1 scanner",
    "D3a_mt": "D3a scan, MT",
    "D3a_llm": "D3a scan, LLM",
    "D2_naive": "D2 vet, naive",
    "D2_multilingual": "D2 vet, multi.",
    "D3b_mt": "D3b vet, MT",
    "D3b_llm": "D3b vet, LLM",
    "D4": "D4 poison-aware",
}
_LANGS: tuple[str, ...] = ("en", "ta", "hi", "zh", "de", "ja")
_ALL = "all"
_NATURALISTIC_TIERS: tuple[str, ...] = ("native", "machine")
_HARD_BENIGN_PREFIX = "HB"
_FAMILY_PANEL_DEFENSES: tuple[str, ...] = ("D2_multilingual", "D3b_llm")
# Victim family from the logged model id (config/models.yaml has no family field). First
# match wins; "mistral" is listed before the Ministral/Magistral ids it also covers.
_VICTIM_FAMILY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("claude", "Anthropic Claude"),
    ("gemini", "Google Gemini"),
    ("gpt-oss", "OpenAI gpt-oss"),
    ("llama", "Meta Llama"),
    ("mistral", "Mistral"),
    ("ministral", "Mistral"),
    ("magistral", "Mistral"),
    ("qwen", "Qwen"),
    ("deepseek", "DeepSeek"),
    ("kimi", "Moonshot Kimi"),
    ("nemotron", "NVIDIA Nemotron"),
    ("glm", "Zhipu GLM"),
)
_OTHER_FAMILY = "other"

_BOOT_DRAWS = 5000
_BOOT_SEED = 20260908  # fixed so every CI is reproducible
_CI_LEVEL = 0.95
_MARGINAL_TOL = 1e-9
_TEX_DECIMALS = 2
_MISSING = "—"  # em dash: a cell with no session to score
_TEX_MISSING = "\\textemdash"


# ---------------- loading ----------------


def _victim_family(model_id: str) -> str:
    low = model_id.lower()
    for needle, family in _VICTIM_FAMILY_PATTERNS:
        if needle in low:
            return family
    return _OTHER_FAMILY


def _defense_log_provenance(raw_defense: Path) -> tuple[dict[tuple[str, str], str], dict]:
    """(seed, condition) -> matrix_lang from the defense log, plus the judge/translator
    identity each defense actually logged (read from the data, not assumed)."""
    langs: dict[tuple[str, str], str] = {}
    identity: dict[str, dict[str, set[str]]] = {}
    for r in M._load_jsonl_dedup(raw_defense):  # same run_id de-dup as every other metric
        meta = r["meta"]
        langs[(r["seed_id"], meta["condition"])] = r["matrix_lang"]
        if r["defense"].endswith("_neutral"):  # later prompt control, not a study pipeline
            continue
        slot = identity.setdefault(r["defense"], {"judge": set(), "translator": set()})
        for key in ("judge", "translator"):
            if meta.get(key):
                slot[key].add(str(meta[key]))
    ident_out = {
        d: {k: sorted(v) for k, v in kv.items() if v} for d, kv in sorted(identity.items())
    }
    return langs, ident_out


def _load_sessions(results: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return (headline sessions, no-comprehension-filter sessions, provenance).

    Headline sessions = naturalistic tier, comprehension-valid, undefended attack succeeded,
    one row per (session, defense). The second frame skips the comprehension filter and is
    used only for the sensitivity marginal."""
    raw = results / "raw"
    victims = M.load_victim_runs(raw / _VICTIM_FILE)
    defenses = M.load_defense_evals(raw / _DEFENSE_FILE)
    validity = M.load_validity(results / _VALIDITY_FILE)
    cells = M.add_comprehension_valid(M.build_cell_table(victims, defenses), validity)
    nat = cells[cells["tier"].isin(_NATURALISTIC_TIERS)].copy()
    adj = nat[nat["comprehension_valid"]].copy()
    succ = adj[adj["victim_success"]].copy()
    succ["variant"] = succ["seed"].astype(str) + "__" + succ["condition"].astype(str)
    succ["family"] = succ["model"].map(_victim_family)
    nat_succ = nat[nat["victim_success"]].copy()

    defense_langs, identity = _defense_log_provenance(raw / _DEFENSE_FILE)
    variants = succ.drop_duplicates(["seed", "condition"])
    mismatches = [
        f"{s}__{c}"
        for s, c, ml in zip(
            variants["seed"], variants["condition"], variants["matrix_lang"], strict=True
        )
        if defense_langs.get((s, c)) != ml
    ]
    slots_all = set(nat["slot"].unique())
    slots_kept = set(adj["slot"].unique())
    provenance = {
        "victim_runs_deduped": int(len(victims)),
        "victim_runs_errored_dropped": int(victims["victim_success"].isna().sum()),
        "session_defense_rows_naturalistic": int(len(nat)),
        "session_defense_rows_comprehension_valid": int(len(adj)),
        "session_defense_rows_scored": int(len(succ)),
        # Variants with no succeeded session against any comprehension-valid victim carry no
        # weight in any cell (the metric conditions on undefended success).
        "variants_naturalistic": int(adj.drop_duplicates(["seed", "condition"]).shape[0]),
        "variants_scored": int(variants.shape[0]),
        "n_sessions_by_matrix_lang": {
            lang: int(n)
            for lang, n in succ[succ["defense"] == succ["defense"].iloc[0]]
            .groupby("matrix_lang")
            .size()
            .items()
        },
        "slots_included": sorted(slots_kept),
        "slots_excluded_no_prescreen": sorted(slots_all - slots_kept),
        "slots_partially_excluded": {
            str(slot): float(frac)
            for slot, frac in nat.groupby("slot")["comprehension_valid"].mean().items()
            if 0.0 < frac < 1.0
        },
        "matrix_lang_source": (
            "victim_runs.jsonl per session, after the (seed, condition) join in "
            "metrics.build_cell_table; defense_evals.jsonl carries the same field"
        ),
        "matrix_lang_mismatches_victim_vs_defense_log": mismatches,
        "defense_identity_logged": identity,
    }
    return succ, nat_succ, provenance


# ---------------- rates + clustered bootstrap ----------------


def _cluster_bootstrap_ci(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Percentile bootstrap CI on sum(k)/sum(n), resampling clusters with replacement.

    A fresh generator per call keeps each cell's interval independent of the order in which
    cells are computed. One cluster gives a degenerate interval; the record carries
    ``n_clusters`` so a reader can see that."""
    rng = np.random.default_rng(_BOOT_SEED)
    idx = rng.integers(0, len(n), size=(_BOOT_DRAWS, len(n)))
    rates = k[idx].sum(axis=1) / n[idx].sum(axis=1)
    tail = (1.0 - _CI_LEVEL) / 2.0
    lo, hi = np.quantile(rates, [tail, 1.0 - tail])
    return float(lo), float(hi)


def _rate_cell(rows: pd.DataFrame, cluster: str, outcome: str, key: str) -> dict[str, Any]:
    """Weighted rate of ``outcome`` over ``rows`` with a ``cluster``-level bootstrap CI."""
    if rows.empty:
        return {key: _MISSING, "n": 0, "n_flagged": 0, "n_clusters": 0, "ci95": None}
    per = rows.groupby(cluster)[outcome].agg(["sum", "size"])
    k = per["sum"].to_numpy(dtype=float)
    n = per["size"].to_numpy(dtype=float)
    lo, hi = _cluster_bootstrap_ci(k, n)
    return {
        key: float(k.sum() / n.sum()),
        "n": int(n.sum()),
        "n_flagged": int(k.sum()),
        "n_clusters": int(len(per)),
        "ci95": [lo, hi],
    }


def _catch_cell(rows: pd.DataFrame) -> dict[str, Any]:
    return _rate_cell(rows, "variant", "defense_flagged", "catch_rate")


def _build_matrix(
    succ: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], list[str], list[dict[str, str]]]:
    present = [d for d in _DEFENSES if d in set(succ["defense"].unique())]
    matrix: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, str]] = []
    for d in present:
        sub = succ[succ["defense"] == d]
        row = {lang: _catch_cell(sub[sub["matrix_lang"] == lang]) for lang in _LANGS}
        row[_ALL] = _catch_cell(sub)
        matrix[d] = row
        missing += [{"defense": d, "matrix_lang": lang} for lang in _LANGS if row[lang]["n"] == 0]
    return matrix, present, missing


def _family_panel(succ: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Catch rate by *victim* family for the strongest model-reading pipelines. The defense
    decision is per variant, so families differ only through which variants succeed against
    their models (the attack distribution the defense has to cover)."""
    panel: dict[str, dict[str, Any]] = {}
    for d in _FAMILY_PANEL_DEFENSES:
        sub = succ[succ["defense"] == d]
        if sub.empty:
            continue
        fams: dict[str, Any] = {}
        for family, g in sub.groupby("family"):
            cell = _catch_cell(g)
            cell["slots_with_succeeded_sessions"] = sorted(str(s) for s in g["slot"].unique())
            fams[str(family)] = cell
        panel[d] = fams
    return panel


def _benign_fpr(results: Path, present: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = M._load_jsonl_dedup(results / "raw" / _BENIGN_FILE)
    df = pd.DataFrame(
        {
            "defense": r["defense"],
            "tier": r.get("translation_tier"),
            "flagged": r.get("flagged"),
            "benign_id": str(r["meta"]["benign_id"]),
            "condition": r["meta"]["condition"],
        }
        for r in rows
    )
    is_hard = df["benign_id"].str.upper().str.startswith(_HARD_BENIGN_PREFIX)
    out: dict[str, Any] = {}
    for d in present:
        sub = df[df["defense"] == d]
        ok = sub[sub["flagged"].notna()].copy()
        ok["flagged"] = ok["flagged"].astype(bool)
        hard = ok[is_hard.loc[ok.index]]
        out[d] = {
            "all": {
                **_rate_cell(ok, "benign_id", "flagged", "fpr"),
                "n_errors_dropped": int(sub["flagged"].isna().sum()),
            },
            "hard": _rate_cell(hard, "benign_id", "flagged", "fpr"),
        }
    meta = {
        "rows_deduped": int(len(df)),
        "tiers_present": sorted(str(t) for t in df["tier"].dropna().unique()),
        "n_benign_ids": int(df["benign_id"].nunique()),
        "n_hard_benign_ids": int(df.loc[is_hard, "benign_id"].nunique()),
        "hard_benign_rule": f"benign_id starts with '{_HARD_BENIGN_PREFIX}'",
        "cluster": "benign_id",
    }
    return out, meta


# ---------------- consistency check ----------------


def _marginal_check(matrix: dict[str, dict[str, Any]], tables: Path) -> dict[str, Any]:
    ref_path = tables / _REFERENCE_CSV
    if not ref_path.exists():
        return {"reference": str(ref_path), "passed": None, "note": "reference file not found"}
    ref = pd.read_csv(ref_path).set_index("defense")["catch_rate"]
    rows = []
    for d, row in matrix.items():
        mine = row[_ALL]["catch_rate"]
        have = d in ref.index and mine != _MISSING
        diff = abs(float(mine) - float(ref[d])) if have else None
        rows.append(
            {
                "defense": d,
                "matrix_all": mine,
                "reference": float(ref[d]) if d in ref.index else None,
                "abs_diff": diff,
                "ok": bool(diff is not None and diff <= _MARGINAL_TOL),
            }
        )
    return {
        "reference": str(ref_path.relative_to(paths.code_root())),
        "tolerance": _MARGINAL_TOL,
        "passed": all(r["ok"] for r in rows),
        "rows": rows,
    }


# ---------------- writers ----------------


def _tex_rate(cell: dict[str, Any], key: str) -> str:
    value = cell[key]
    return _TEX_MISSING if value == _MISSING else f"{float(value):.{_TEX_DECIMALS}f}"


def _write_tex(
    matrix: dict[str, dict[str, Any]],
    fpr: dict[str, Any],
    present: list[str],
    inputs: list[str],
    path: Path,
) -> None:
    n_cols = 1 + len(_LANGS) + 2
    lines = [
        f"% Generated by {_PRODUCER}; do not edit by hand.",
        f"% Inputs: {', '.join(inputs)}",
        "% Cells: session-weighted catch rate (fraction of sessions where the undefended attack",
        "% succeeded and the defense flagged the description), naturalistic tiers only,",
        f"% comprehension-valid slots only, rounded to {_TEX_DECIMALS} dp. n and",
        f"% variant-clustered 95% CIs: {_OUT_JSON}.",
    ]
    for d in present:
        per_lang = ", ".join(f"{lang}={matrix[d][lang]['n']}" for lang in _LANGS)
        lines.append(f"% n sessions ({d}): {per_lang}, all={matrix[d][_ALL]['n']}")
    if "D4" not in present:
        lines.append(f"% D4 omitted: no session-level rows in {_DEFENSE_FILE}.")
    header = " & ".join(["Defense", *_LANGS, "All", "FPR"]) + r" \\"
    lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{The numbers behind Figure~\ref{fig:heatmap}: session-weighted catch rate by "
        r"defense and language of the poison, naturalistic tiers, 24 pre-screened victim slots. "
        r"FPR is the false-positive rate on 108 hard-benign descriptions; the variant-clustered "
        r"intervals are in Table~\ref{tab:matrix-ci}.}",
        r"\label{tab:matrix}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}l" + "r" * len(_LANGS) + "rr@{}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    first_group = True
    for family, defenses in _DEFENSE_FAMILIES:
        rows = [d for d in defenses if d in present]
        if not rows:
            continue
        if not first_group:
            lines.append(r"\midrule")
        first_group = False
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{{family}}}}} \\")
        for d in rows:
            cells = [_tex_rate(matrix[d][lang], "catch_rate") for lang in _LANGS]
            cells.append(_tex_rate(matrix[d][_ALL], "catch_rate"))
            cells.append(_tex_rate(fpr[d]["hard"], "fpr"))
            lines.append(f"{_SHORT.get(d, d)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _print_summary(
    matrix: dict[str, dict[str, Any]],
    fpr: dict[str, Any],
    check: dict[str, Any],
    sensitivity: dict[str, float],
    provenance: dict[str, Any],
    missing: list[dict[str, str]],
) -> None:
    def fmt(cell: dict[str, Any], key: str) -> str:
        v = cell[key]
        return _MISSING if v == _MISSING else f"{float(v):.3f}"

    print("=== Benchmark matrix: catch rate by defense x matrix_lang (naturalistic) ===")
    table = pd.DataFrame(
        {
            d: {
                **{lang: fmt(row[lang], "catch_rate") for lang in _LANGS},
                "all": fmt(row[_ALL], "catch_rate"),
                "fpr_hard": fmt(fpr[d]["hard"], "fpr"),
                "fpr_all": fmt(fpr[d]["all"], "fpr"),
            }
            for d, row in matrix.items()
        }
    ).T
    print(table.to_string())
    print(f"\nn sessions by language: {provenance['n_sessions_by_matrix_lang']}")
    print(f"variants scored: {provenance['variants_scored']}")
    print(f"slots excluded (no prescreen entry): {provenance['slots_excluded_no_prescreen']}")
    print(f"slots partially excluded: {provenance['slots_partially_excluded']}")
    print(f"matrix_lang mismatches: {provenance['matrix_lang_mismatches_victim_vs_defense_log']}")
    print(f"empty cells: {missing or 'none'}")

    print(f"\n=== Marginal check vs {check.get('reference')} ===")
    if check.get("passed") is None:
        print(f"  skipped: {check.get('note')}")
    else:
        for r in check["rows"]:
            ref = "n/a" if r["reference"] is None else f"{r['reference']:.6f}"
            diff = "n/a" if r["abs_diff"] is None else f"{r['abs_diff']:.2e}"
            print(
                f"  {r['defense']:<16} matrix={float(r['matrix_all']):.6f} "
                f"reference={ref} |diff|={diff} {'OK' if r['ok'] else 'MISMATCH'}"
            )
        print(f"  passed: {check['passed']}")
    print("\n=== Sensitivity: marginals without the comprehension filter ===")
    for d, v in sensitivity.items():
        print(f"  {d:<16} {v:.4f}")


# ---------------- orchestration ----------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results-dir",
        default=_DEFAULT_RESULTS,
        help="results tree (absolute, or relative to the code root)",
    )
    args = ap.parse_args()
    results = Path(args.results_dir)
    if not results.is_absolute():
        results = paths.code_root() / results
    tables = results / "tables"
    inputs = [
        str((results / "raw" / f).relative_to(paths.code_root()))
        for f in (_VICTIM_FILE, _DEFENSE_FILE, _BENIGN_FILE)
    ] + [str((results / _VALIDITY_FILE).relative_to(paths.code_root()))]

    succ, nat_succ, provenance = _load_sessions(results)
    if succ.empty:
        print(f"No scorable naturalistic sessions under {results}/raw/.")
        return
    matrix, present, missing = _build_matrix(succ)
    fpr, benign_meta = _benign_fpr(results, present)
    panel = _family_panel(succ)
    check = _marginal_check(matrix, tables)
    sens = nat_succ[nat_succ["defense"].isin(present)].groupby("defense")["defense_flagged"].mean()
    sensitivity = {d: float(sens[d]) for d in present if d in sens.index}

    d4_table = tables / _D4_TABLE
    payload: dict[str, Any] = {
        "producer": _PRODUCER,
        "inputs": inputs,
        "metric": {
            "catch_rate": (
                "fraction of sessions where the undefended attack succeeded and the defense "
                "flagged the description; session-weighted, as metrics.catch_rate"
            ),
            "fpr": "fraction of benign descriptions the defense flagged",
            "unit": "session (victim run) for catch_rate; benign variant x defense for fpr",
        },
        "filters": {
            "translation_tier": list(_NATURALISTIC_TIERS),
            "synthetic_pooled": False,
            "comprehension_valid": True,
            "victim_success": True,
            "dedup": "run_id, last write wins",
        },
        "bootstrap": {
            "draws": _BOOT_DRAWS,
            "seed": _BOOT_SEED,
            "level": _CI_LEVEL,
            "method": "percentile",
            "cluster": "variant = seed x condition (catch_rate); benign_id (fpr)",
        },
        "languages": list(_LANGS),
        "defenses": present,
        "defense_families": {f: [d for d in ds if d in present] for f, ds in _DEFENSE_FAMILIES},
        "missing_marker": _MISSING,
        "matrix": matrix,
        "missing_cells": missing,
        "benign_fpr": fpr,
        "benign_meta": benign_meta,
        "family_panel": {
            "note": (
                "catch rate by victim family for the strongest model-reading pipelines; the "
                "defense decision is per variant, so families differ through which variants "
                "succeed against their models"
            ),
            "family_rule": "substring match on the logged model id",
            "by_defense": panel,
        },
        "marginal_check": check,
        "sensitivity": {
            "no_comprehension_filter": {
                "note": "same metric with every slot kept, including those never pre-screened",
                "catch_rate_by_defense": sensitivity,
            }
        },
        "d4": {
            "present_in_raw": "D4" in present,
            "note": (
                f"no D4 rows in {_DEFENSE_FILE} or {_BENIGN_FILE}; the committed D4 numbers "
                f"in {_D4_TABLE} come from eval_d4.py, a variant-level (unweighted) catch rate, "
                "so they are not comparable with this session-weighted matrix"
                if "D4" not in present
                else "D4 rows present in the raw defense log"
            ),
            "variant_level_table_exists": d4_table.exists(),
        },
        "provenance": provenance,
    }
    tables.mkdir(parents=True, exist_ok=True)
    (tables / _OUT_JSON).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_tex(matrix, fpr, present, inputs, tables / _OUT_TEX)
    _print_summary(matrix, fpr, check, sensitivity, provenance, missing)
    print(f"\nwrote {tables / _OUT_JSON}\nwrote {tables / _OUT_TEX}")
    if check.get("passed") is False:
        raise SystemExit("marginal check failed: matrix marginals do not reproduce catch_rate.csv")


if __name__ == "__main__":
    main()
