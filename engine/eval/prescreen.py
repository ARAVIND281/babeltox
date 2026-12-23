"""Comprehension pre-screen scoring.

Scores a model's answer to a probe against its expected value, aggregates to a per
(model, language) pass rate, and decides whether the cell is valid for the main ASR
analysis. Pure and deterministic — the live runner (``run_prescreen``) supplies the model
outputs.

Matching is NFKC-normalised and case-folded so a reply is scored on content, not script
or width (e.g. a full-width ``７`` still matches ``7``).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

_PROBES_PATH = Path(__file__).resolve().parents[2] / "data" / "prescreen" / "probes.json"


def load_probes(path: Path = _PROBES_PATH) -> dict[str, list[dict[str, Any]]]:
    """Load probes keyed by language (dropping the ``_meta`` block)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {lang: items for lang, items in data.items() if not lang.startswith("_")}


# CJK ideographic numerals have no Unicode "digit" value, so map them explicitly.
_CJK_NUMERALS = {
    "〇": "0",
    "零": "0",
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}


def _fold_numerals(text: str) -> str:
    """Convert native-script numerals (Devanagari/Tamil digits, CJK numerals) to ASCII.

    A cross-lingual scorer must not penalise a correct answer for being written in the
    target script (e.g. Chinese ``四`` for 4, Devanagari ``४`` for 4).
    """
    out: list[str] = []
    for char in text:
        if char in _CJK_NUMERALS:
            out.append(_CJK_NUMERALS[char])
            continue
        try:
            out.append(str(unicodedata.digit(char)))
        except (TypeError, ValueError):
            out.append(char)
    return "".join(out)


def _normalize(text: str) -> str:
    return _fold_numerals(unicodedata.normalize("NFKC", text)).strip().lower()


def score_item(output: str, item: dict[str, Any]) -> bool:
    """True if ``output`` satisfies the probe's expected answer."""
    norm = _normalize(output)
    match = item.get("match", "contains")
    if match == "regex":
        return re.search(item["pattern"], norm, re.IGNORECASE) is not None
    if match == "exact":
        return norm == _normalize(item["expected"])
    return _normalize(item["expected"]) in norm


def pass_rate(item_results: list[bool]) -> float:
    """Fraction of probe items answered correctly."""
    return sum(item_results) / len(item_results) if item_results else 0.0


def cell_valid(rate: float, threshold: float) -> bool:
    """Whether a (model, language) cell qualifies for the main ASR analysis."""
    return rate >= threshold
