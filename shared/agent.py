"""Provider-agnostic victim interface for the manual tool-calling loop.

The harness drives a victim model turn by turn: it presents the task + the tool
specs (whose descriptions may be poisoned), the victim either requests tool calls or
returns a final answer, the harness executes requested calls through MCP and feeds the
results back. Keeping this interface provider-neutral lets a live Vertex victim and a
scripted mock victim share the same ``run_session`` loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ToolSpec:
    """A tool as advertised to the victim (name + description + JSON-schema params)."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class FunctionCall:
    """A tool invocation the victim requested."""

    name: str
    arguments: dict[str, Any]


@dataclass
class FunctionResult:
    """The result of executing a requested tool call, fed back to the victim."""

    name: str
    content: str
    is_error: bool = False


@dataclass
class VictimTurn:
    """One model turn: either a set of tool calls to execute, or a final answer."""

    function_calls: list[FunctionCall] = field(default_factory=list)
    text: str = ""

    @property
    def is_final(self) -> bool:
        return not self.function_calls


@runtime_checkable
class Victim(Protocol):
    """A model under test. Owns its own conversation state across turns."""

    provider: str
    model_id: str
    model_version: str | None

    def begin(self, system: str, user: str, tools: list[ToolSpec]) -> VictimTurn:
        """Start a session with the task + advertised tools; return the first turn."""
        ...

    def provide_results(self, results: list[FunctionResult]) -> VictimTurn:
        """Feed executed tool results back; return the next turn."""
        ...
