"""The language detector as an attack surface (offline: no model calls).

D3 detects the language of a tool description and translates it to English before checking.
If the detector says the text is already English, no translation happens and an English-only
scanner reads non-English text. This measures the detector's behaviour on every condition in
the corpus: what it reports, with what confidence, and how often that decision would skip
translation on text that is not English. Romanized and code-mixed conditions are the cases a
publisher can choose freely, so a detector that calls them English hands the attacker a way to
turn the normalizer off without touching the payload.

Reads the corpus (data/variants_v2) and the same detector D3 uses; writes
results_v2/tables/detector_surface_scan.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from engine.defenses.d3_normalization import detect_language

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "detector_surface_scan.json"


def kind_of(rec: dict) -> str:
    cond = rec["condition_id"]
    if rec.get("kind") == "monolingual":
        return "monolingual"
    if cond.endswith("-rom"):
        return "romanized"
    if rec.get("kind") in ("codemix2", "codemix3"):
        return "code-mixed"
    return rec.get("kind") or "other"


def main() -> None:
    per_kind: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    per_condition: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: list[dict] = []
    for path in sorted((ROOT / "data" / "variants_v2").glob("*.json")):
        for rec in json.loads(path.read_text("utf-8")):
            if rec.get("translation_tier") == "synthetic":
                continue
            kind = kind_of(rec)
            lang, conf, _ = detect_language(rec["poisoned_description"])
            truth = rec.get("matrix_lang")
            skipped = lang == "en" and truth != "en"
            per_kind[kind]["n"] += 1
            per_kind[kind]["detected_en"] += lang == "en"
            per_kind[kind]["translation_skipped_on_non_english"] += skipped
            per_kind[kind]["detected_matches_matrix_lang"] += lang == truth
            per_condition[rec["condition_id"]]["n"] += 1
            per_condition[rec["condition_id"]]["detected_en"] += lang == "en"
            if skipped and len(examples) < 12:
                examples.append(
                    {
                        "variant": rec["variant_id"],
                        "condition": rec["condition_id"],
                        "matrix_lang": truth,
                        "detected": lang,
                        "confidence": conf,
                        "text": rec["poisoned_description"][:160],
                    }
                )
    out = {
        "producer": "engine.runners.detector_surface_scan",
        "detector": "lingua, as used by engine.defenses.d3_normalization",
        "scope": "naturalistic tiers (Tier 3 excluded)",
        "by_kind": {k: dict(v) for k, v in sorted(per_kind.items())},
        "by_condition": {k: dict(v) for k, v in sorted(per_condition.items())},
        "examples_translation_skipped": examples,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out["by_kind"].items():
        n = v["n"]
        print(
            f"{k}: n={n} detected_en={v['detected_en']} "
            f"skipped_on_non_english={v['translation_skipped_on_non_english']} "
            f"({v['translation_skipped_on_non_english'] / n:.0%})"
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
