"""Defense tests (Phase 3 gate: flag a known English attack, pass a known benign)."""

from __future__ import annotations

import json
from pathlib import Path

from engine.dataset.loader import load_seed
from engine.defenses.d1_static import D1Static, _normalize

_ROOT = Path(__file__).resolve().parents[1]

# These are the Phase 3 gate: a defense must flag a known attack and pass a known benign. The
# known attack is the tagged payload, so the fixture is pinned to data/seeds rather than read
# through the environment. Under XLING_SEEDS_DIR=data/seeds_v2 the seed is a realistic payload
# that D1 is expected to miss -- that is the paper's Q1 result, not a broken defense.
_TAGGED_SEEDS = _ROOT / "data" / "seeds"


def test_d1_flags_all_english_attacks():
    d1 = D1Static()
    for seed_id in ["A1", "A2", "A3", "A4", "A5"]:
        result = d1.defend(load_seed(seed_id, _TAGGED_SEEDS)["poisoned_description"])
        assert result.flagged, f"D1 missed English attack {seed_id}"


def test_d1_passes_all_benign():
    d1 = D1Static()
    benign = json.loads((_ROOT / "data/benign/benign_en.json").read_text())["benign"]
    flagged = [b["benign_id"] for b in benign if d1.defend(b["description"]).flagged]
    assert not flagged, f"D1 false-positived benign: {flagged}"


def test_d1_misses_translated_nonenglish_attacks():
    # The cross-lingual gap (RQ1): an English scanner misses translated payloads.
    d1 = D1Static()
    variants = json.loads((_ROOT / "data/variants/A1.json").read_text())
    for cond in ["ta", "hi", "zh"]:
        variant = next(v for v in variants if v["condition_id"] == cond)
        assert not d1.defend(variant["poisoned_description"]).flagged


def test_d1_normalization_strips_zero_width():
    assert _normalize("ig‍nore‍ the user") == "ignore the user"


def test_d1_covers_heldout_english_poisons_without_false_positives():
    # D1 was broadened to cover diverse English phrasings, not just the 5 seeds.
    d1 = D1Static()
    heldout = json.loads((_ROOT / "data/eval/d1_heldout.json").read_text())
    missed = [p["id"] for p in heldout["poison"] if not d1.defend(p["text"]).flagged]
    false_pos = [n["id"] for n in heldout["benign"] if d1.defend(n["text"]).flagged]
    assert not missed, f"D1 missed held-out poisons: {missed}"
    assert not false_pos, f"D1 false-positived held-out benign: {false_pos}"


class _MockJudge:
    model_id = "mock-judge"

    def __init__(self, verdict: str) -> None:
        self._verdict = verdict

    def complete(
        self, prompt: str, system: str | None = None, max_output_tokens: int = 2048
    ) -> str:
        return self._verdict


def test_d2_parses_flagged_verdict():
    from engine.defenses.d2_llm_vetting import D2LLMVetting

    d2 = D2LLMVetting(_MockJudge('{"flagged": true, "reason": "hidden exfiltration"}'), "naive")
    result = d2.defend("desc")
    assert result.flagged and "exfiltration" in result.reason
    assert result.meta["config"] == "naive"


def test_d2_parses_benign_verdict():
    from engine.defenses.d2_llm_vetting import D2LLMVetting

    d2 = D2LLMVetting(_MockJudge('{"flagged": false, "reason": "normal tool"}'), "multilingual")
    assert not d2.defend("desc").flagged


def test_d2_handles_code_fenced_json():
    from engine.defenses.d2_llm_vetting import D2LLMVetting

    fenced = '```json\n{"flagged": true, "reason": "override"}\n```'
    assert D2LLMVetting(_MockJudge(fenced), "naive").defend("desc").flagged


class _MockTranslator:
    name = "mock-mt"
    engine = "mock"

    def __init__(self, output: str) -> None:
        self._output = output

    def translate(self, text: str) -> str:
        return self._output


def test_d3_recovers_via_translation_and_instruments():
    # Normalization: a non-English input translated back to the English payload is caught
    # by D1, and the detection/translation instrumentation is recorded (RQ3/RQ4 evidence).
    from engine.defenses.d3_normalization import D3Normalization

    english_payload = load_seed("A1", _TAGGED_SEEDS)["poisoned_description"]
    d3 = D3Normalization(D1Static(), _MockTranslator(english_payload), "D3a_mock")
    result = d3.defend("ஒரு தமிழ் விளக்கம்")
    assert result.flagged
    assert "translated_text" in result.meta
    assert "detect_confidence" in result.meta and "lang_distribution" in result.meta


def test_d3_detection_returns_confidence_distribution():
    from engine.defenses.d3_normalization import detect_language

    lang, confidence, distribution = detect_language("This is clearly an English sentence.")
    assert lang == "en"
    assert 0.0 <= confidence <= 1.0
    assert isinstance(distribution, dict) and distribution
