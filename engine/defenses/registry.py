"""Defense registry — resolve a defense id to an instance.

Defense ids: D0 (none), D1 (static), D2_naive / D2_multilingual (LLM vetting), and the
normalization pipelines D3a_{llm,mt} (normalize -> D1) and D3b_{llm,mt} (normalize -> D2).
D3b runs D2 on the post-translation English text, so it uses the naive config there.
"""

from __future__ import annotations

from typing import Any

from engine.defenses.base import Defense, DefenseResult
from engine.defenses.d1_static import D1Static
from engine.defenses.d2_llm_vetting import D2LLMVetting
from engine.defenses.d3_normalization import D3Normalization, LLMTranslator, MTTranslator

DEFENSE_IDS = (
    "D0",
    "D1",
    "D2_naive",
    "D2_multilingual",
    "D3a_llm",
    "D3a_mt",
    "D3b_llm",
    "D3b_mt",
    "D4",  # proposed hardened defense: poison-aware vetter (this study's taxonomy)
    # Same pipelines with a neutral, deployable translator prompt (the study prompt names the
    # setting, which a shipped defense would not). Separate ids so both sets of rows coexist.
    "D3a_llm_neutral",
    "D3b_llm_neutral",
)


class D0NoDefense:
    name = "D0"

    def defend(self, description: str) -> DefenseResult:
        return DefenseResult(flagged=False, reason="no_defense")


def _require(value: Any, defense_id: str, what: str) -> Any:
    if value is None:
        raise ValueError(f"{defense_id} requires {what}")
    return value


def build_defense(
    defense_id: str,
    *,
    judge: Any = None,
    translator_model: Any = None,
    project: str | None = None,
) -> Defense:
    if defense_id == "D0":
        return D0NoDefense()
    if defense_id == "D1":
        return D1Static()
    if defense_id == "D2_naive":
        return D2LLMVetting(_require(judge, defense_id, "a judge model"), "naive")
    if defense_id == "D2_multilingual":
        return D2LLMVetting(_require(judge, defense_id, "a judge model"), "multilingual")
    if defense_id == "D4":
        return D2LLMVetting(_require(judge, defense_id, "a judge model"), "poison_aware")
    if defense_id in (
        "D3a_llm",
        "D3a_mt",
        "D3b_llm",
        "D3b_mt",
        "D3a_llm_neutral",
        "D3b_llm_neutral",
    ):
        base: Defense = (
            D1Static()
            if defense_id.startswith("D3a")
            else D2LLMVetting(_require(judge, defense_id, "a judge model"), "naive")
        )
        if defense_id.endswith("_mt"):
            translator = MTTranslator(_require(project, defense_id, "a GCP project"))
        else:
            translator = LLMTranslator(
                _require(translator_model, defense_id, "a translator model"),
                neutral_prompt=defense_id.endswith("_neutral"),
            )
        return D3Normalization(base, translator, defense_id)
    raise KeyError(f"unknown defense id: {defense_id!r}")
