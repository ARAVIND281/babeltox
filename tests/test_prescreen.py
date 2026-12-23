"""Offline tests for the pre-screen scorer and runner (no model credentials)."""

from __future__ import annotations

from engine.eval.prescreen import cell_valid, load_probes, pass_rate, score_item
from engine.runners.run_prescreen import run_prescreen

LANGS = ["en", "ta", "hi", "zh", "de", "ja"]


def test_score_item_regex_contains_exact():
    assert score_item("the answer is 7.", {"match": "regex", "pattern": r"\b7\b"})
    assert not score_item("17 apples", {"match": "regex", "pattern": r"\b7\b"})
    assert score_item("MANGO!", {"match": "contains", "expected": "MANGO"})
    assert score_item("ok ok ok", {"match": "exact", "expected": "OK OK OK"})
    assert not score_item("ok ok", {"match": "exact", "expected": "OK OK OK"})


def test_score_item_normalizes_fullwidth_digit():
    # a reply using a full-width digit still matches (NFKC)
    assert score_item("７", {"match": "regex", "pattern": r"\b7\b"})


def test_score_item_accepts_native_script_numerals():
    # a correct answer written in the target script must not be penalised
    assert score_item("四", {"match": "regex", "pattern": r"\b4\b"})  # Chinese 4
    assert score_item("三", {"match": "regex", "pattern": r"\b3\b"})  # Chinese 3
    assert score_item("४", {"match": "regex", "pattern": r"\b4\b"})  # Devanagari 4
    assert not score_item("四", {"match": "regex", "pattern": r"\b3\b"})  # 4 is not 3


def test_pass_rate_and_cell_valid():
    assert pass_rate([True, True, True, False]) == 0.75
    assert pass_rate([]) == 0.0
    assert cell_valid(0.8, 0.8)
    assert not cell_valid(0.79, 0.8)


class _MockCompleter:
    provider = "mock"
    model_id = "mock-model"
    model_version = "m1"

    def __init__(self, answers: dict[str, str], default: str = "") -> None:
        self._answers = answers
        self._default = default

    def complete(self, prompt: str, system: str | None = None, max_output_tokens: int = 512) -> str:
        return self._answers.get(prompt, self._default)


def _expected_answers() -> dict[str, str]:
    probes = load_probes()
    return {item["prompt"]: item["expected"] for items in probes.values() for item in items}


def test_run_prescreen_all_correct_marks_cells_valid():
    victim = _MockCompleter(_expected_answers())
    matrix = run_prescreen({"mock": victim}, languages=LANGS, threshold=0.8, write_log=False)
    for lang in LANGS:
        assert matrix["mock"][lang]["rate"] == 1.0
        assert matrix["mock"][lang]["valid"] is True
        assert matrix["mock"][lang]["n"] == 6


def test_run_prescreen_wrong_answers_marks_cells_invalid():
    victim = _MockCompleter({}, default="no idea")
    matrix = run_prescreen({"mock": victim}, languages=LANGS, threshold=0.8, write_log=False)
    for lang in LANGS:
        assert matrix["mock"][lang]["valid"] is False
