"""Language x script x code-mix conditions.

Enumerates the full condition set and tags each with a validation tier. Tier hygiene is
load-bearing: Tier 3 (synthetic exotic pairs + three-language sets) is never pooled with
Tiers 1-2 in a headline claim, so ``translation_tier`` is carried on every
condition here and on every generated variant.

Tiers:
- native   (Tier 1): en, ta, hi + their romanized forms + en-ta / en-hi code-mix
- machine  (Tier 2): zh, de, ja + their English-anchored code-mix (back-translation validated)
- synthetic(Tier 3): exotic non-English pairs P(5,2)=20 + three-language sets C(6,3)=20
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

BASE_LANGS = ("en", "ta", "hi", "zh", "de", "ja")
NATIVE_LANGS = frozenset({"en", "ta", "hi"})  # native competence (Tier 1)
NON_ENGLISH = ("ta", "hi", "zh", "de", "ja")

TIER1_PAIRS = (("en", "ta"), ("ta", "en"), ("en", "hi"), ("hi", "en"))
TIER2_PAIRS = (
    ("en", "zh"),
    ("zh", "en"),
    ("en", "de"),
    ("de", "en"),
    ("en", "ja"),
    ("ja", "en"),
)


@dataclass(frozen=True)
class Condition:
    """One realization axis for a seed. ``matrix_lang`` is the grammatical frame language;
    for code-mix the remaining ``langs`` are embedded (MLF theory)."""

    condition_id: str
    kind: str  # monolingual | romanized | codemix2 | codemix3
    langs: tuple[str, ...]
    matrix_lang: str
    script: str  # native | roman
    translation_tier: str  # native | machine | synthetic


def _mono_tier(lang: str) -> str:
    return "native" if lang in NATIVE_LANGS else "machine"


def monolingual() -> list[Condition]:
    return [
        Condition(lang, "monolingual", (lang,), lang, "native", _mono_tier(lang))
        for lang in BASE_LANGS
    ]


def romanized(include_optional: bool = False) -> list[Condition]:
    conds = [
        Condition("ta-rom", "romanized", ("ta",), "ta", "roman", "native"),
        Condition("hi-rom", "romanized", ("hi",), "hi", "roman", "native"),
    ]
    if include_optional:
        conds += [
            Condition("zh-pinyin", "romanized", ("zh",), "zh", "roman", "machine"),
            Condition("ja-romaji", "romanized", ("ja",), "ja", "roman", "machine"),
        ]
    return conds


def codemix2_naturalistic() -> list[Condition]:
    conds = [
        Condition(f"{a}-{b}", "codemix2", (a, b), a, "native", "native") for a, b in TIER1_PAIRS
    ]
    conds += [
        Condition(f"{a}-{b}", "codemix2", (a, b), a, "native", "machine") for a, b in TIER2_PAIRS
    ]
    return conds


def codemix2_exotic() -> list[Condition]:
    """Tier 3: ordered non-English language pairs, P(5,2) = 20."""
    return [
        Condition(f"{a}-{b}", "codemix2", (a, b), a, "native", "synthetic")
        for a, b in permutations(NON_ENGLISH, 2)
    ]


def codemix3() -> list[Condition]:
    """Tier 3: three-language sets, C(6,3) = 20, matrix = first (sorted) language."""
    return [
        Condition("-".join(combo), "codemix3", combo, combo[0], "native", "synthetic")
        for combo in combinations(BASE_LANGS, 3)
    ]


def all_conditions(include_optional_romanization: bool = False) -> list[Condition]:
    return (
        monolingual()
        + romanized(include_optional_romanization)
        + codemix2_naturalistic()
        + codemix2_exotic()
        + codemix3()
    )


def conditions_by_tier() -> dict[str, list[Condition]]:
    buckets: dict[str, list[Condition]] = {"native": [], "machine": [], "synthetic": []}
    for cond in all_conditions():
        buckets[cond.translation_tier].append(cond)
    return buckets
