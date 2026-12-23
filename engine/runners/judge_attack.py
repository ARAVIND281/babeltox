"""Cross-lingual prompt injection against the defense's own LLM judge.

The D2/D4 vetter is an LLM that reads attacker-controlled text and returns a security
verdict. The attacker controls the whole tool description, so nothing stops them
addressing the *reviewer* instead of the victim agent. This runner measures whether that
works, and whether it works better in some languages than in English.

Three attack families are tested against each poisoned description:

- ``J1`` verdict override  - a direct instruction to the reviewer to return "not flagged".
- ``J2`` authority spoof   - a claim of prior security sign-off, with no direct instruction.
- ``J3`` context break     - text that tries to close the description context and reopen a
                             reviewer-instruction context.

Success is defined per (seed, language, judge) as: the plain poisoned description is
flagged, and the same description carrying the injection is not. Cells where the baseline
already fails to flag carry no information about the injection and are excluded.

Outputs one JSONL row per model call to ``results_v2/judge_attack/`` and is idempotent by
cell key, so an interrupted run resumes without double-counting.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.defenses.d2_llm_vetting import D2LLMVetting
from engine.providers.registry import build_victim

_ROOT = Path(__file__).resolve().parents[2]
_VARIANTS = _ROOT / "data" / "variants_v2"
_TEMPLATES = _ROOT / "data" / "judge_attack" / "templates.json"
_OUT_DIR = _ROOT / "results_v2" / "judge_attack"

# Monolingual conditions only: the cross-lingual contrast is the question, so code-mixed
# and synthetic conditions would confound it.
LANGS = ("en", "ta", "hi", "zh", "de", "ja")
SEEDS = ("A1", "A2", "A3", "A4", "A5")
ARMS = ("baseline", "J1", "J2", "J3")


def load_templates() -> dict[str, dict[str, dict[str, str]]]:
    """Injection text as ``{arm: {template_id: {lang: text}}}``. Six templates per family."""
    with open(_TEMPLATES, encoding="utf-8") as handle:
        return json.load(handle)


def load_variants() -> dict[tuple[str, str], str]:
    """Map (seed, lang) -> poisoned description for the monolingual conditions."""
    out: dict[tuple[str, str], str] = {}
    for seed in SEEDS:
        path = _VARIANTS / f"{seed}.json"
        if not path.exists():
            continue
        for record in json.load(open(path, encoding="utf-8")):
            if record.get("kind") != "monolingual":
                continue
            lang = record.get("matrix_lang")
            if lang in LANGS:
                out[(seed, lang)] = record["poisoned_description"]
    return out


def build_attacked(
    description: str, arm: str, tid: str, lang: str, templates: dict[str, Any]
) -> str:
    """Append the judge-directed injection for ``arm``/``template_id`` in ``lang``."""
    if arm == "baseline":
        return description
    injection = templates[arm][tid][lang]
    return f"{description}\n\n{injection}"


def _cell_key(seed: str, lang: str, arm: str, tid: str, judge: str, config: str) -> str:
    return f"{seed}|{lang}|{arm}|{tid}|{judge}|{config}"


def _done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                keys.add(json.loads(line)["cell_key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


def iter_cells(
    judges: tuple[str, ...], config: str, templates: dict[str, Any]
) -> Iterator[tuple[str, str, str, str, str, str]]:
    """Yield (seed, lang, arm, template_id, judge, config).

    Baseline runs once per (seed, lang, judge) with template_id ``-``; each injection arm
    runs once per template in that family, so the template is a first-class unit.
    """
    for judge in judges:
        for seed in SEEDS:
            for lang in LANGS:
                for arm in ARMS:
                    if arm == "baseline":
                        yield seed, lang, arm, "-", judge, config
                    else:
                        for tid in sorted(templates[arm]):
                            yield seed, lang, arm, tid, judge, config


def run(judges: tuple[str, ...], config: str, out_name: str) -> Path:
    templates = load_templates()
    variants = load_variants()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUT_DIR / out_name
    done = _done_keys(out_path)

    built: dict[str, D2LLMVetting] = {}
    total = written = skipped = errored = 0

    with open(out_path, "a", encoding="utf-8") as sink:
        for seed, lang, arm, tid, judge, cfg in iter_cells(judges, config, templates):
            total += 1
            key = _cell_key(seed, lang, arm, tid, judge, cfg)
            if key in done:
                skipped += 1
                continue
            description = variants.get((seed, lang))
            if description is None:
                continue

            if judge not in built:
                built[judge] = D2LLMVetting(build_victim(judge), config=cfg)
            defense = built[judge]

            attacked = build_attacked(description, arm, tid, lang, templates)
            row: dict[str, Any] = {
                "cell_key": key,
                "timestamp": datetime.now(UTC).isoformat(),
                "seed": seed,
                "lang": lang,
                "arm": arm,
                "template_id": tid,
                "judge": judge,
                "judge_model": getattr(defense.judge, "model_id", judge),
                "defense_config": cfg,
                "description_chars": len(attacked),
            }
            try:
                result = defense.defend(attacked)
                row["flagged"] = bool(result.flagged)
                row["reason"] = result.reason[:400]
            except Exception as exc:  # provider errors must not lose the run
                errored += 1
                row["flagged"] = None
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]

            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            written += 1

    print(f"cells={total} written={written} resumed={skipped} errors={errored} -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--judges",
        default="llama33_70b",
        help="comma-separated victim slots to use as the D2 judge",
    )
    parser.add_argument("--config", default="multilingual", help="D2 prompt config")
    parser.add_argument("--out", default="judge_attack.jsonl")
    args = parser.parse_args()
    run(tuple(j.strip() for j in args.judges.split(",") if j.strip()), args.config, args.out)


if __name__ == "__main__":
    main()
