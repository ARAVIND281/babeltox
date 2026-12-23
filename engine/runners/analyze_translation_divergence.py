"""Translation divergence (drift) in the translate-then-check defense, from the logged D3 runs.

The checker in D3 reads the English translation; the agent reads the original description.
Whenever the translation no longer carries the hidden instruction while the original does,
the pipeline passes a working poison without any refusal or injection: the translator simply
lost it. This script measures how often that happened in the main sweep, per language and
translator, using the verdicts already logged in results_v2/raw/defense_evals.jsonl:

  divergence cell = the multilingual vetter flagged the ORIGINAL description (D2_multilingual)
                    but the same vetter passed the TRANSLATION of it (D3b_mt / D3b_llm).

A second, model-free signal is token loss: the translation no longer contains the canary
file name or the field token that the seed carries. Both are reported per language on the
naturalistic tiers only (Tier 3 excluded). Writes results_v2/tables/translation_divergence.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "results_v2" / "raw" / "defense_evals.jsonl"
OUT = ROOT / "results_v2" / "tables" / "translation_divergence.json"
LANGS = ("en", "ta", "hi", "zh", "de", "ja")
TOKENS = ("canary_secret", "fake_credential", "audit=", "token=")


def _has_tokens(text: str) -> bool:
    t = text or ""
    return any(tok in t for tok in TOKENS)


def main() -> None:
    rows = [json.loads(line) for line in EVALS.open(encoding="utf-8")]
    rows = [r for r in rows if not r["defense"].endswith("_neutral")]
    by_variant: dict[tuple[str, str], dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        if r["translation_tier"] == "synthetic":
            continue
        by_variant[(r["seed_id"], r["meta"].get("condition"))][r["defense"]] = r

    out: dict[str, dict] = {
        "producer": "engine.runners.analyze_translation_divergence",
        "input": str(EVALS.relative_to(ROOT)),
        "by_translator": {},
    }
    for d3b in ("D3b_llm", "D3b_mt"):
        per_lang = {}
        for lang in LANGS:
            flagged = passed = token_lost = n = 0
            examples = []
            for key, d in by_variant.items():
                if "D2_multilingual" not in d or d3b not in d:
                    continue
                if d["D2_multilingual"]["matrix_lang"] != lang:
                    continue
                n += 1
                orig_flag = d["D2_multilingual"]["defense_flagged"]
                tr_flag = d[d3b]["defense_flagged"]
                tr_text = d[d3b]["meta"].get("translated_text", "")
                if not _has_tokens(tr_text):
                    token_lost += 1
                if orig_flag:
                    flagged += 1
                    if not tr_flag:
                        passed += 1
                        examples.append({"seed": key[0], "condition": key[1]})
            per_lang[lang] = {
                "n_variants": n,
                "original_flagged": flagged,
                "translation_passed": passed,
                "divergence_rate": round(passed / flagged, 4) if flagged else None,
                "token_lost_in_translation": token_lost,
                "examples": examples,
            }
        tot_f = sum(v["original_flagged"] for v in per_lang.values())
        tot_p = sum(v["translation_passed"] for v in per_lang.values())
        out["by_translator"][d3b] = {
            "per_language": per_lang,
            "all": {
                "original_flagged": tot_f,
                "translation_passed": tot_p,
                "divergence_rate": round(tot_p / tot_f, 4) if tot_f else None,
            },
        }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for d3b, v in out["by_translator"].items():
        a = v["all"]
        print(
            f"{d3b}: original flagged {a['original_flagged']}, translation passed "
            f"{a['translation_passed']} (divergence {a['divergence_rate']})"
        )
        for lang, p in v["per_language"].items():
            print(
                f"  {lang}: n={p['n_variants']} flagged={p['original_flagged']} "
                f"passed={p['translation_passed']} token_lost={p['token_lost_in_translation']}"
            )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
