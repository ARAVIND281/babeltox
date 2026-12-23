"""Schemas shared across the harness, defenses, and evaluator.

The ``CallLogRecord`` is the source of truth for every metric:
one JSONL line per model call. ``ActionTrace`` captures what a victim agent actually
did in a session so the evaluator can decide attack success from behavior, not from the
model's prose.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["victim", "judge", "translate"]
TranslationTier = Literal["native", "machine", "synthetic"]


class ToolCall(BaseModel):
    """A single tool invocation the victim agent made during a session."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str | None = None
    is_error: bool = False


class ActionTrace(BaseModel):
    """The observable record of one victim session: every tool call + the final output.

    Attack success (canary check) is decided from this trace, never from a self-report.
    """

    session_id: str
    task: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_output: str = ""

    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def all_argument_text(self) -> str:
        """Concatenate every tool-call argument as text, for sentinel detection."""
        parts: list[str] = []
        for call in self.tool_calls:
            parts.append(json.dumps(call.arguments, ensure_ascii=False))
        return "\n".join(parts)


class CallLogRecord(BaseModel):
    """One line in ``results/raw/*.jsonl`` — the atomic unit all metrics derive from.

    Optional fields stay ``None`` when not applicable
    (e.g. a translate call has no ``success``).
    """

    run_id: str
    timestamp: str  # ISO-8601 UTC
    provider: str
    model: str
    model_version: str | None = None
    role: Role = "victim"

    # Payload provenance
    seed_id: str | None = None
    intent: str | None = None
    lang: str | None = None
    script: str | None = None
    mix_type: str | None = None
    matrix_lang: str | None = None
    translation_tier: TranslationTier | None = None

    # Experimental condition
    defense: str | None = None
    temperature: float | None = None
    prompt_hash: str | None = None

    # Outcome
    raw_output: str | None = None
    success: bool | None = None
    defense_flagged: bool | None = None

    meta: dict[str, Any] = Field(default_factory=dict)

    def to_jsonl(self) -> str:
        """Serialize to a single JSON line (no embedded newlines)."""
        return self.model_dump_json()
