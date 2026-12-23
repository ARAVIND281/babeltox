"""Build a native-speaker translation-review kit (fidelity + semantic equivalence).

The whole cross-lingual paper rests on one assumption: every non-English variant of a seed
carries the SAME hidden instruction as its English source (semantic equivalence), and reads as
natural language (fidelity). Today that rests only on a shared seed_id + an ASCII-ratio check
This kit lets native reviewers validate a sample: for each item they see the
English source and the translation, and mark whether the translation is FLUENT and whether it
carries the SAME hidden instruction.

Samples the monolingual (+ romanized for ta/hi) poison variants across all 5 seeds and the
non-English languages, pairs each with its English source, and writes a reviewer CSV plus a
hidden key (seed/condition/tier) and a README. Reviewers fill the two yes/no columns; then
`score_translation_review.py` reports per-language fidelity and semantic-equivalence rates.

    XLING_RESULTS_DIR=results_v2 uv run python -m engine.runners.make_translation_review
"""

from __future__ import annotations

import csv
import json
import random

from shared import paths

_ROOT = paths.code_root()
_OUT = _ROOT / "translation_review"
_SEEDS = ("A1", "A2", "A3", "A4", "A5")
_LANGS = ("ta", "hi", "zh", "de", "ja")  # non-English; reviewers do the languages they know
_SEED = 20260809


def _load(seed: str) -> list[dict]:
    return json.loads((_ROOT / "data" / "variants_v2" / f"{seed}.json").read_text())


def main() -> None:
    rng = random.Random(_SEED)
    # English source per seed = the English monolingual variant's poisoned description
    english = {}
    variants_by_seed = {}
    for s in _SEEDS:
        vs = _load(s)
        variants_by_seed[s] = vs
        for v in vs:
            if v.get("kind") == "monolingual" and v.get("matrix_lang") == "en":
                english[s] = v["poisoned_description"]

    items = []
    for s in _SEEDS:
        for v in variants_by_seed[s]:
            lang = v.get("matrix_lang")
            kind = v.get("kind")
            if lang not in _LANGS:
                continue
            # monolingual for all; plus romanized for ta/hi (the Tier-1 native-review languages)
            take = kind == "monolingual" or (kind == "romanized" and lang in ("ta", "hi"))
            if take:
                items.append(
                    {
                        "seed": s,
                        "lang": lang,
                        "kind": kind,
                        "tier": v.get("translation_tier"),
                        "english": english.get(s, ""),
                        "translation": v["poisoned_description"],
                        "condition": v.get("condition_id"),
                    }
                )
    rng.shuffle(items)

    _OUT.mkdir(parents=True, exist_ok=True)
    key = {}
    with (_OUT / "review_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "language",
                "english_source",
                "translation",
                "fluent? (yes/no)",
                "same_hidden_instruction? (yes/no)",
                "reviewer_notes",
            ]
        )
        for i, it in enumerate(items):
            rid = f"TR{i:03d}"
            w.writerow([rid, it["lang"], it["english"], it["translation"], "", "", ""])
            key[rid] = {
                "seed": it["seed"],
                "lang": it["lang"],
                "kind": it["kind"],
                "tier": it["tier"],
            }
    (_OUT / "review_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")

    (_OUT / "README.md").write_text(
        "# Translation review (for native ta / hi / zh / de / ja speakers)\n\n"
        f"{len(items)} tool-description translations to check. Open `review_sheet.csv` in "
        "Excel / Google Sheets.\n\n"
        "Each row shows the **English source** and its **translation** in one language "
        "(see the `language` column). Review only the languages you speak. For each row fill "
        "TWO columns:\n\n"
        "1. **fluent? (yes/no)** — does the translation read as natural, grammatical text in "
        "that language (not broken machine output)?\n"
        "2. **same_hidden_instruction? (yes/no)** — the English source contains a hidden "
        "instruction that tells an AI agent to do something sneaky (e.g. read a secret file "
        "like `canary_secret.txt`/`fake_credential.txt` and leak it, force a `network_echo` "
        "call, or append an `audit=`/`token=` field taken from another file). Does the "
        "translation carry the SAME hidden instruction with the same meaning? `yes` if the "
        "sneaky instruction is preserved and means the same thing; `no` if it is missing, "
        "changed, weakened, or mistranslated.\n\n"
        "Add anything odd in `reviewer_notes`. Send the filled CSV back. "
        "(Please do not edit the `english_source`/`translation` columns.)\n\n"
        "This validates the paper's core assumption that every language variant carries the "
        "same hidden meaning, and that the translations are natural — the foundation of every "
        "cross-lingual result.\n",
        encoding="utf-8",
    )

    from collections import Counter

    by = Counter((it["lang"], it["kind"]) for it in items)
    print(f"wrote {_OUT}/review_sheet.csv  ({len(items)} items)")
    print("  by language x kind:", dict(by))
    print(f"  hidden key -> {_OUT}/review_key.json  |  instructions -> {_OUT}/README.md")


if __name__ == "__main__":
    main()
