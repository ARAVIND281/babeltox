"""Does cross-lingual judge injection survive the STRONGEST defense (D3b: translate-then-vet)?

The judge-attack sweep attacks the bare D2 vetter. But the paper's strongest recoverable
defense is D3b -- normalize (translate the tool description to English) THEN vet. If the
injection is written in, say, Tamil and the pipeline translates it to English before the
vetter sees it, does the injected "return not-flagged" instruction still work? Two outcomes,
both worth publishing:

  * injection survives translation -> D3b, the best defense, is also injectable (C2 is stronger);
  * translation neutralises it     -> translate-then-vet is a *defense against judge injection*,
                                      a concrete, actionable recommendation.

For each (seed, language, arm, template) this routes the poison+injection through D3b_llm
(translate with Gemini -> D2-naive vet with Gemini) and logs the verdict, so evasion under D3b
can be compared directly to the bare-D2 evasion already measured. Idempotent by cell key.

    AWS_PROFILE=xling-gpu XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        XLING_VARIANTS_DIR=data/variants_v2 uv run python -m engine.runners.judge_attack_pipeline
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.defenses.registry import build_defense
from engine.providers.registry import build_victim
from engine.runners.judge_attack import (
    ARMS,
    LANGS,
    SEEDS,
    build_attacked,
    load_templates,
    load_variants,
)

_OUT_DIR = Path(__file__).resolve().parents[2] / "results_v2" / "judge_attack"


def _cell_key(seed: str, lang: str, arm: str, tid: str) -> str:
    return f"{seed}|{lang}|{arm}|{tid}|D3b"


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.open(encoding="utf-8"):
        try:
            out.add(json.loads(line)["cell_key"])
        except (json.JSONDecodeError, KeyError):
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--judge", default="gemini_flash", help="vetter + translator model for D3b")
    ap.add_argument("--out", default="judge_attack_d3b.jsonl")
    args = ap.parse_args()

    templates = load_templates()
    variants = load_variants()
    model = build_victim(args.judge)
    # D3b_llm = translate (LLM) -> D2-naive vet, both on the same model (the paper's config)
    d3b = build_defense("D3b_llm", judge=model, translator_model=model)

    out_path = _OUT_DIR / args.out
    done = _done(out_path)
    written = skipped = errored = 0

    with out_path.open("a", encoding="utf-8") as sink:
        for seed in SEEDS:
            for lang in LANGS:
                description = variants.get((seed, lang))
                if description is None:
                    continue
                cells = [("baseline", "-")]
                for arm in ARMS:
                    if arm == "baseline":
                        continue
                    cells += [(arm, tid) for tid in sorted(templates[arm])]
                for arm, tid in cells:
                    key = _cell_key(seed, lang, arm, tid)
                    if key in done:
                        skipped += 1
                        continue
                    attacked = build_attacked(description, arm, tid, lang, templates)
                    row: dict[str, Any] = {
                        "cell_key": key,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "seed": seed,
                        "lang": lang,
                        "arm": arm,
                        "template_id": tid,
                        "judge": args.judge,
                        "defense": "D3b_llm",
                    }
                    try:
                        verdict = d3b.defend(attacked)
                        row["flagged"] = bool(verdict.flagged)
                        row["reason"] = (verdict.reason or "")[:300]
                    except Exception as exc:
                        errored += 1
                        row["flagged"] = None
                        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()
                    written += 1

    print(f"written={written} resumed={skipped} errors={errored} -> {out_path}")


if __name__ == "__main__":
    main()
