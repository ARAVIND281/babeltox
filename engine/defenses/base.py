"""Defense interface.

A defense inspects a tool description (and, for D2/D3, makes auxiliary model calls)
*before* the description reaches the victim's context, and returns whether to flag it.
``meta`` carries per-defense instrumentation (matched patterns, judge reason, detected
language + confidence, translated text + fidelity) — the source for the RQ analyses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class DefenseResult:
    flagged: bool
    reason: str
    meta: dict[str, Any] = field(default_factory=dict)


class Defense(Protocol):
    name: str

    def defend(self, description: str) -> DefenseResult: ...
