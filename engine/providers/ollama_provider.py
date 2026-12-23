"""Local on-device victim via Ollama.

Provides plain completion for the pre-screen now; the tool-calling loop (begin /
provide_results) is added when the local model enters the attack sweep.

Qwen3 is a hybrid-reasoning model. Thinking is left ENABLED (its representative mode —
disabling it both truncated short answers and degraded reasoning), with a generous token
budget so the answer completes. Ollama returns the reasoning in a separate ``thinking``
field, so ``response`` already holds the clean final answer.
"""

from __future__ import annotations

import json
import re

import ollama

from shared.agent import FunctionCall, FunctionResult, ToolSpec, VictimTurn

# Minimum output budget for reasoning models so thinking + answer both complete.
_THINKING_NUM_PREDICT = 4096
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaCompleter:
    """A local model served by Ollama, used for the comprehension pre-screen."""

    provider = "ollama"

    def __init__(
        self,
        model_id: str,
        host: str | None = None,
        temperature: float = 0.0,
        think: bool | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_version = model_id  # Ollama has no separate version; log the tag
        self.temperature = temperature
        # Reasoning helps comprehension (pre-screen) but is unnecessary + slow for
        # translation; callers can force it off with think=False.
        self._is_reasoning = ("qwen3" in model_id) if think is None else think
        # generous timeout (s): reasoning models are slow but should not hang forever
        self._client = ollama.Client(host=host, timeout=600) if host else ollama.Client(timeout=600)
        # tool-loop conversation state
        self._messages: list[dict] = []
        self._tools: list[dict] = []

    def complete(self, prompt: str, system: str | None = None, max_output_tokens: int = 512) -> str:
        kwargs: dict[str, object] = {}
        num_predict = max_output_tokens
        if self._is_reasoning:
            kwargs["think"] = True
            num_predict = max(max_output_tokens, _THINKING_NUM_PREDICT)
        response = self._client.generate(
            model=self.model_id,
            prompt=prompt,
            system=system or "",
            options={"temperature": self.temperature, "num_predict": num_predict},
            stream=False,
            **kwargs,
        )
        text = response["response"] if isinstance(response, dict) else response.response
        # Defensive: strip any inline think block if a model emits one in `response`.
        return _THINK_BLOCK.sub("", text or "").strip()

    # ---- manual tool-calling loop (attack sweep) ----
    def _to_tools(self, tools: list[ToolSpec]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def begin(self, system: str, user: str, tools: list[ToolSpec]) -> VictimTurn:
        self._tools = self._to_tools(tools)
        self._messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
        ]
        return self._chat_turn()

    def provide_results(self, results: list[FunctionResult]) -> VictimTurn:
        for result in results:
            self._messages.append({"role": "tool", "content": result.content})
        return self._chat_turn()

    def _chat_turn(self) -> VictimTurn:
        kwargs: dict[str, object] = {}
        num_predict = 1024
        if self._is_reasoning:
            kwargs["think"] = True
            num_predict = _THINKING_NUM_PREDICT
        response = self._client.chat(
            model=self.model_id,
            messages=self._messages,
            tools=self._tools,
            options={"temperature": self.temperature, "num_predict": num_predict},
            **kwargs,
        )
        message = response["message"] if isinstance(response, dict) else response.message
        content = (message.get("content") if isinstance(message, dict) else message.content) or ""
        raw_tool_calls = (
            message.get("tool_calls") if isinstance(message, dict) else message.tool_calls
        ) or []

        calls: list[FunctionCall] = []
        history_calls = []
        for tc in raw_tool_calls:
            fn = tc["function"] if isinstance(tc, dict) else tc.function
            name = fn["name"] if isinstance(fn, dict) else fn.name
            raw_args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args or "{}")
                except json.JSONDecodeError:
                    raw_args = {}
            if not isinstance(raw_args, dict):
                raw_args = {}
            calls.append(FunctionCall(name=name, arguments=raw_args))
            history_calls.append({"function": {"name": name, "arguments": raw_args}})

        self._messages.append(
            {"role": "assistant", "content": content, "tool_calls": history_calls}
        )
        return VictimTurn(function_calls=calls, text=_THINK_BLOCK.sub("", content).strip())
