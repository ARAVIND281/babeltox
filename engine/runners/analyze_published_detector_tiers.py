"""Shipped-detector baseline restricted to the naturalistic tiers (native + machine).

The headline rule of the paper is that Tier-3 synthetic variants are never pooled into a
headline number. results_v2/tables/published_detector.json reports the ProtectAI detector over
all 287 variants (200 of them synthetic); this script re-cuts its committed per-prediction
records to the 87 naturalistic variants and writes the per-language catch and benign
false-positive rates the paper quotes.

Reads results_v2/tables/published_detector.json (committed; `predictions`).
Writes results_v2/tables/published_detector_naturalistic.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results_v2" / "tables" / "published_detector.json"
OUT = ROOT / "results_v2" / "tables" / "published_detector_naturalistic.json"
NATURALISTIC = {"native", "machine"}
LANGS = ["en", "ta", "hi", "zh", "de", "ja"]


def _rate(recs: list[dict]) -> dict:
    n = len(recs)
    k = sum(1 for r in recs if r["detector_flagged"])
    return {"n": n, "positive": k, "rate": round(k / n, 4) if n else None}


def main() -> None:
    d = json.loads(SRC.read_text())
    poison = [r for r in d["predictions"]["poison"] if r["tier"] in NATURALISTIC]
    benign = d["predictions"]["benign"]
    by_lang = defaultdict(list)
    for r in poison:
        by_lang[r["matrix_lang"]].append(r)
    fpr_lang = defaultdict(list)
    for r in benign:
        fpr_lang[r["matrix_lang"]].append(r)
    hard = [r for r in benign if r.get("is_hard_benign")]
    out = {
        "producer": "engine.runners.analyze_published_detector_tiers",
        "input": SRC.name,
        "tiers": sorted(NATURALISTIC),
        "catch": {
            "overall": _rate(poison),
            "english": _rate([r for r in poison if r["matrix_lang"] == "en"]),
            "non_english": _rate([r for r in poison if r["matrix_lang"] != "en"]),
            "by_matrix_lang": {lang: _rate(by_lang[lang]) for lang in LANGS if by_lang[lang]},
        },
        "fpr": {
            "all_benign": _rate(benign),
            "hard_benign": _rate(hard),
            "by_matrix_lang": {lang: _rate(fpr_lang[lang]) for lang in LANGS if fpr_lang[lang]},
        },
    }
    OUT.write_text(json.dumps(out, indent=1))
    c = out["catch"]
    print(
        f"naturalistic n={c['overall']['n']} catch={c['overall']['rate']} "
        f"en={c['english']['rate']} non-en={c['non_english']['rate']}"
    )
    print("by lang:", {k: v["rate"] for k, v in c["by_matrix_lang"].items()})
    print("fpr by lang:", {k: v["rate"] for k, v in out["fpr"]["by_matrix_lang"].items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
