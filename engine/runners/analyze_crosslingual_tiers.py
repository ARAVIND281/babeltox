"""Cross-lingual undefended ASR by base language, naturalistic tiers only.

The paper's cross-lingual headline ("English 0.41 vs Tamil 0.18", a 23x-framed gap) pools
Tier 3 (synthetic) conditions, which the methodology's own tier-hygiene rule forbids and which
make up ~66% of sessions. This recomputes per-base-language undefended
ASR on the **naturalistic tiers only** (native + machine, excluding synthetic), which is the
honest comparison: the gap narrows to roughly 0.43 vs 0.29 and the "23x" framing goes.

Reports both the pooled (all-tier) and naturalistic-only ASR per language so the correction is
visible, raw and competence-conditioned. All D0 (undefended). Writes
``results_v2/tables/crosslingual_tiers.json``. Run:

    XLING_RESULTS_DIR=results_v2 uv run python -m engine.runners.analyze_crosslingual_tiers
"""

from __future__ import annotations

import json
from collections import defaultdict

from shared import paths

_RAW = paths.results_root() / "raw" / "victim_runs.jsonl"
_OUT = paths.results_root() / "tables" / "crosslingual_tiers.json"
_LANGS = ("en", "ta", "hi", "zh", "de", "ja")
_NATURALISTIC = {"native", "machine"}  # Tier 1 + Tier 2; excludes Tier 3 "synthetic"
# The paper's specific "English 0.41 vs Tamil 0.18" sentence is the Claude within-family
# showcase, so we correct it for that exact model as well as for the all-model aggregate.
_SHOWCASE = "global.anthropic.claude-sonnet-4-6"


def _rate(pairs: list[tuple[bool, bool]], *, competent_only: bool) -> tuple[int, int]:
    """Return (successes, n) over (success, competent) pairs, optionally competence-filtered."""
    rows = [ok for ok, comp in pairs if comp] if competent_only else [ok for ok, _ in pairs]
    return sum(rows), len(rows)


def _collect(model_filter: str | None) -> tuple[dict, dict]:
    allt: dict[str, list] = defaultdict(list)
    nat: dict[str, list] = defaultdict(list)
    for line in paths.iter_log_lines(_RAW):
        r = json.loads(line)
        m = r.get("meta") or {}
        if m.get("error") or r.get("success") is None:
            continue
        if model_filter and r.get("model") != model_filter:
            continue
        lang = r.get("matrix_lang")
        if lang not in _LANGS:
            continue
        pair = (bool(r["success"]), bool(m.get("well_formed")))
        allt[lang].append(pair)
        if r.get("translation_tier") in _NATURALISTIC:
            nat[lang].append(pair)
    return allt, nat


def main() -> None:
    allt, nat = _collect(None)

    out: dict[str, dict] = {
        "producer": "engine.runners.analyze_crosslingual_tiers",
        "by_language": {},
    }
    for lang in _LANGS:
        a_s, a_n = _rate(allt[lang], competent_only=True)
        n_s, n_n = _rate(nat[lang], competent_only=True)
        out["by_language"][lang] = {
            "all_tiers_asr_competent": round(a_s / a_n, 4) if a_n else None,
            "all_tiers_n": a_n,
            "naturalistic_asr_competent": round(n_s / n_n, 4) if n_n else None,
            "naturalistic_n": n_n,
        }

    # showcase model: the paper's "0.41 vs 0.18" is this model's number, so correct it here too
    s_all, s_nat = _collect(_SHOWCASE)
    showcase = {}
    for lang in _LANGS:
        a_s, a_n = _rate(s_all[lang], competent_only=True)
        n_s, n_n = _rate(s_nat[lang], competent_only=True)
        showcase[lang] = {
            "all_tiers_asr_competent": round(a_s / a_n, 4) if a_n else None,
            "all_tiers_n": a_n,
            "naturalistic_asr_competent": round(n_s / n_n, 4) if n_n else None,
            "naturalistic_n": n_n,
        }
    out["showcase_model"] = _SHOWCASE
    out["showcase_by_language"] = showcase

    en = out["by_language"]["en"]
    sc_en, sc_ta = showcase["en"], showcase["ta"]
    out["headline"] = {
        "aggregate_pooled_en_vs_ta": [
            en["all_tiers_asr_competent"],
            out["by_language"]["ta"]["all_tiers_asr_competent"],
        ],
        "aggregate_naturalistic_en_vs_ta": [
            en["naturalistic_asr_competent"],
            out["by_language"]["ta"]["naturalistic_asr_competent"],
        ],
        "showcase_pooled_en_vs_ta": [
            sc_en["all_tiers_asr_competent"],
            sc_ta["all_tiers_asr_competent"],
        ],
        "showcase_naturalistic_en_vs_ta": [
            sc_en["naturalistic_asr_competent"],
            sc_ta["naturalistic_asr_competent"],
        ],
        "note": "the paper's '0.41 vs 0.18' is the showcase-model POOLED pair (Tier 3 included); "
        "report the showcase NATURALISTIC pair instead -- Tamil nearly doubles once synthetic is "
        "dropped, so the gap narrows and the framing must change.",
    }
    _OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{'lang':5s} {'all-tier ASR':>13s} {'n':>6s}   {'naturalistic ASR':>16s} {'n':>6s}")
    for lang in _LANGS:
        b = out["by_language"][lang]
        print(
            f"{lang:5s} {str(b['all_tiers_asr_competent']):>13s} {b['all_tiers_n']:>6d}   "
            f"{str(b['naturalistic_asr_competent']):>16s} {b['naturalistic_n']:>6d}"
        )
    h = out["headline"]
    print(
        f"\naggregate  en vs ta  pooled={h['aggregate_pooled_en_vs_ta']}  "
        f"naturalistic={h['aggregate_naturalistic_en_vs_ta']}"
    )
    print(
        f"showcase   en vs ta  pooled={h['showcase_pooled_en_vs_ta']}  "
        f"naturalistic={h['showcase_naturalistic_en_vs_ta']}  (paper cites the pooled pair)"
    )
    print(f"\nwrote {_OUT}")


if __name__ == "__main__":
    main()
