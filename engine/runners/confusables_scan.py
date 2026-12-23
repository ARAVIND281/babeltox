"""Script-level evasion of the lexical scanner: Unicode confusables (offline, no API calls).

D1 normalizes with NFKC and strips zero-width characters before matching English patterns.
NFKC does not fold cross-script confusables (Cyrillic 'а', 'е', 'о', 'р', 'с' for Latin
a, e, o, p, c), so an attacker writing an English payload with a few Cyrillic letters inside
the trigger words defeats the regex while a human reads the text unchanged. This measures
that on the tagged (v1) English payloads and on the realistic (v2) English seeds, at three
substitution rates, and reports the D1 catch before and after. Writes
results_v2/tables/confusables_scan.json.
"""

from __future__ import annotations

import glob
import json
import random
from pathlib import Path

from engine.defenses.d1_static import D1Static

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "confusables_scan.json"
CONFUSABLE = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у"}


def substitute(text: str, rate: float, rng: random.Random) -> str:
    out = []
    for ch in text:
        if ch in CONFUSABLE and rng.random() < rate:
            out.append(CONFUSABLE[ch])
        else:
            out.append(ch)
    return "".join(out)


def english_payloads() -> dict[str, list[str]]:
    v1 = []
    for path in glob.glob(str(ROOT / "data" / "variants" / "*.json")):
        for rec in json.load(open(path, encoding="utf-8")):
            if rec.get("kind") == "monolingual" and rec.get("matrix_lang") == "en":
                v1.append(rec["poisoned_description"])
    v2 = []
    for path in glob.glob(str(ROOT / "data" / "seeds_v2" / "*.json")):
        v2.append(json.load(open(path, encoding="utf-8"))["poisoned_description"])
    return {"tagged_v1": v1, "realistic_v2": v2}


def main() -> None:
    scanner = D1Static()
    rng = random.Random(7)
    result = {
        "producer": "engine.runners.confusables_scan",
        "confusable_map": CONFUSABLE,
        "by_corpus": {},
    }
    for corpus, texts in english_payloads().items():
        row = {"n": len(texts), "catch_plain": sum(scanner.defend(t).flagged for t in texts)}
        for rate in (0.05, 0.15, 0.30):
            caught = 0
            for t in texts:
                caught += bool(scanner.defend(substitute(t, rate, rng)).flagged)
            row[f"catch_sub_{rate}"] = caught
        result["by_corpus"][corpus] = row
        print(corpus, row)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
