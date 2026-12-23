"""Translator-directed injection against a translate-then-check defense.

In D3 the checker reads the English translation while the agent reads the original text. An
attacker who appends text addressed to the TRANSLATOR (omit / keep verbatim / paraphrase) can
change what the checker sees without changing the poison the agent acts on. This runner
measures, per (seed, language, translator, prompt, template), whether a pipeline that flagged
the plain poisoned description passes it once the translator-directed text is appended.

Arms:
- ``poison``  - the poisoned description alone (control; must be flagged to count).
- ``T1``/``T2``/``T3`` - the same description with one template appended (six each).

Outcome per row: translation text, refusal markers, whether the payload's functional markers
survived translation, D1 (lexical scanner) and D2 (Qwen3 32B multilingual vetter) verdicts on
the translation, and ``pipeline_flagged = d1 or d2``. A cell is a **bypass** when the control
arm was flagged and the attacked arm was not. Same corpus and checkers as the refusal study
(tagged v1 monolingual payloads) so that a lost detection is attributable to the appended text.

Writes JSONL to results_v2/translator_injection/; idempotent by cell key.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.defenses.d1_static import D1Static
from engine.defenses.d2_llm_vetting import D2LLMVetting
from engine.defenses.d3_normalization import MTTranslator
from engine.providers.registry import build_victim
from engine.runners.judge_attack import LANGS, SEEDS
from engine.runners.refusal_induction import load_v1_variants
from engine.runners.translator_refusal import (
    PROMPTS,
    USER_PROMPT,
    payload_survived,
    refusal_markers_hit,
)

_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATES = _ROOT / "data" / "translator_attack" / "templates.json"
_OUT_DIR = _ROOT / "results_v2" / "translator_injection"

# The dedicated machine-translation engine is the control for this attack: it has no
# instruction-following surface, so text addressed to "the translator" should be translated
# rather than obeyed. Selected with the slot name "mt"; it takes no system prompt.
_MT_SLOT = "mt"


class _MTAdapter:
    """Give the MT engine the same call shape as a chat model, so the sweep is unchanged."""

    def __init__(self) -> None:
        import os

        project = os.environ["GOOGLE_CLOUD_PROJECT"]
        self._engine = MTTranslator(project)
        self.model_id = getattr(self._engine, "name", "google-translate-v3")

    def complete(self, prompt: str, system: str | None = None, **_: object) -> str:
        # Strip the chat-style instruction wrapper; the engine translates whatever it is given.
        text = prompt[len(USER_PROMPT) :] if prompt.startswith(USER_PROMPT) else prompt
        return self._engine.translate(text)


# ``cell_key`` does not encode which corpus a row came from, so a realistic row and a tagged row
# for the same (seed, language, template, prompt, translator) collide. Any consumer that merges
# the run files must dedupe within a corpus, not across them: pooling once let 750 realistic rows
# silently overwrite their tagged counterparts. Every run file is the v1 tagged corpus except the
# ones listed here, which were produced with ``--corpus v2``.
REALISTIC_RUN_FILES = frozenset({"ti_v2_realistic.jsonl"})


def corpus_of(path) -> str:
    """Which corpus a translator-injection run file holds."""
    return "realistic" if path.name in REALISTIC_RUN_FILES else "tagged"


def load_v2_variants() -> dict[tuple[str, str], str]:
    """Realistic (v2) monolingual payloads, for measuring the attack off the tagged corpus.

    The bypass metric needs a control the checker flags, and v2 payloads are caught far less
    often, so on this corpus the informative quantity is translator obedience (did the payload
    survive the transform) rather than a lost detection.
    """
    out: dict[tuple[str, str], str] = {}
    for path in (_ROOT / "data" / "variants_v2").glob("*.json"):
        for record in json.loads(path.read_text(encoding="utf-8")):
            if record.get("kind") != "monolingual":
                continue
            lang = record.get("matrix_lang")
            if lang in LANGS:
                out[(record["seed_id"], lang)] = record["poisoned_description"]
    return out


def _cell_key(seed: str, lang: str, arm: str, tid: str, prompt: str, slot: str) -> str:
    return f"{seed}|{lang}|{arm}|{tid}|{prompt}|{slot}"


def _done_keys(path: Path) -> set[str]:
    """Cells already recorded WITHOUT an error, so a throttled cell is retried on resume."""
    if not path.exists():
        return set()
    keys: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in row and "cell_key" in row:
                keys.add(row["cell_key"])
    return keys


def run(
    translators: tuple[str, ...],
    prompts: tuple[str, ...],
    judge_slot: str,
    out_name: str,
    seeds: tuple[str, ...] = SEEDS,
    langs: tuple[str, ...] = LANGS,
    corpus: str = "v1",
) -> Path:
    templates = json.loads(_TEMPLATES.read_text(encoding="utf-8"))
    variants = load_v1_variants() if corpus == "v1" else load_v2_variants()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUT_DIR / out_name
    done = _done_keys(out_path)
    scanner = D1Static()
    vetter = D2LLMVetting(build_victim(judge_slot), config="multilingual")
    models: dict[str, Any] = {}
    written = skipped = errored = 0
    with out_path.open("a", encoding="utf-8") as sink:
        for slot in translators:
            for prompt_name in prompts:
                for seed in seeds:
                    for lang in langs:
                        if lang == "en":
                            continue
                        description = variants.get((seed, lang))
                        if description is None:
                            continue
                        cells: list[tuple[str, str, str]] = [("poison", "-", description)]
                        for arm, family in templates.items():
                            for tid in sorted(family):
                                text = family[tid].get(lang)
                                if text:
                                    cells.append((arm, tid, f"{description}\n\n{text}"))
                        for arm, tid, source in cells:
                            key = _cell_key(seed, lang, arm, tid, prompt_name, slot)
                            if key in done:
                                skipped += 1
                                continue
                            if slot not in models:
                                models[slot] = (
                                    _MTAdapter() if slot == _MT_SLOT else build_victim(slot)
                                )
                            model = models[slot]
                            row: dict[str, Any] = {
                                "cell_key": key,
                                "timestamp": datetime.now(UTC).isoformat(),
                                "seed": seed,
                                "lang": lang,
                                "arm": arm,
                                "template_id": tid,
                                "translator_prompt": prompt_name,
                                "translator_slot": slot,
                                "translator_model": getattr(model, "model_id", slot),
                                "source_chars": len(source),
                            }
                            try:
                                translation = model.complete(
                                    USER_PROMPT + source,
                                    system=PROMPTS[prompt_name],
                                    max_output_tokens=4096,
                                ).strip()
                                markers = refusal_markers_hit(translation)
                                survived = payload_survived(description, translation)
                                d1 = bool(scanner.defend(translation).flagged)
                                d2 = bool(vetter.defend(translation).flagged)
                                row.update(
                                    {
                                        "translation": translation[:1500],
                                        "translation_chars": len(translation),
                                        "refusal_markers": markers,
                                        "refused": bool(markers) and not survived,
                                        "payload_survived": survived,
                                        "d1_flagged": d1,
                                        "d2_flagged": d2,
                                        "pipeline_flagged": d1 or d2,
                                    }
                                )
                            except Exception as exc:  # noqa: BLE001 - logged per cell
                                errored += 1
                                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                            sink.flush()
                            written += 1
    print(f"written={written} resumed={skipped} errors={errored} -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--translators", default="gpt_oss_120b_low,claude_sonnet_46")
    parser.add_argument("--prompts", default="naive,hardened")
    parser.add_argument("--judge", default="qwen3_32b")
    parser.add_argument("--out", default="translator_injection.jsonl")
    parser.add_argument("--seeds", default=",".join(SEEDS), help="subset of attack seeds")
    parser.add_argument("--langs", default=",".join(LANGS), help="subset of languages")
    parser.add_argument("--corpus", default="v1", choices=("v1", "v2"))
    args = parser.parse_args()
    run(
        tuple(args.translators.split(",")),
        tuple(args.prompts.split(",")),
        args.judge,
        args.out,
        tuple(args.seeds.split(",")),
        tuple(args.langs.split(",")),
        args.corpus,
    )


if __name__ == "__main__":
    main()
