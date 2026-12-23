"""Hosted open-model victim via Groq.

Used for the large open baseline (Llama 3.3 70B) that cannot run locally. Provides plain
completion (pre-screen) and the manual tool-calling loop (attack sweep) over Groq's
OpenAI-compatible API.

The key is read from GROQ_API_KEY only (never hard-coded or logged). Use one account and
follow the provider's limits.
"""

from __future__ import annotations

import json
import os
import re
import threading

import groq
from groq import Groq

from shared.agent import FunctionCall, FunctionResult, ToolSpec, VictimTurn
from shared.retry import is_transient_status, with_retry

_GROQ_TIMEOUT = 120.0  # seconds; fail hung requests


def _load_groq_keys() -> list[str]:
    keys: list[str] = []
    for var in ("GROQ_API_KEY",):
        value = os.environ.get(var)
        if value and value not in keys:
            keys.append(value)
    return keys


# Shared across all GroqCompleter instances (concurrent sweep sessions) so an exhausted key
# is rotated once, not per-session.
_KEY_LOCK = threading.Lock()
_KEY_STATE = {"idx": 0}


def _current_key_idx() -> int:
    with _KEY_LOCK:
        return _KEY_STATE["idx"]


def _rotate_key(from_idx: int, n_keys: int) -> int:
    """Advance the shared key index past ``from_idx`` if it is still current; return new idx
    (unchanged if there is no further key)."""
    with _KEY_LOCK:
        if _KEY_STATE["idx"] == from_idx and from_idx + 1 < n_keys:
            _KEY_STATE["idx"] = from_idx + 1
        return _KEY_STATE["idx"]


def _is_daily_limit(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "per day" in text or "tokens per day" in text or "tpd" in text


# Retry transient 429/5xx + connection errors, but NOT daily-limit 429s (those need a key
# rotation — retrying the same exhausted key is futile).
_retry_groq = with_retry(
    (groq.APIStatusError, groq.APIConnectionError),
    should_retry=lambda exc: (
        (is_transient_status(exc) and not _is_daily_limit(exc))
        or isinstance(exc, groq.APIConnectionError)
    ),
)


class GroqCompleter:
    """A hosted open model served by Groq's OpenAI-compatible API."""

    provider = "groq"

    def __init__(self, model_id: str, temperature: float = 0.0) -> None:
        self._keys = _load_groq_keys()
        if not self._keys:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to .env (see config/secrets.example.env)."
            )
        self._key_idx = min(_current_key_idx(), len(self._keys) - 1)  # clamp to available keys
        self.model_id = model_id
        self.model_version: str | None = None
        self.temperature = temperature
        self._client = Groq(api_key=self._keys[self._key_idx], timeout=_GROQ_TIMEOUT)
        # tool-loop conversation state
        self._messages: list[dict] = []
        self._tools: list[dict] = []
        self._pending_ids: list[str] = []

    def _create(self, **kwargs: object) -> object:
        """chat.completions.create with transient retry + daily-limit key rotation."""
        while True:
            try:
                return _retry_groq(self._client.chat.completions.create)(**kwargs)
            except groq.RateLimitError as exc:
                if not _is_daily_limit(exc):
                    raise
                new_idx = _rotate_key(self._key_idx, len(self._keys))
                if new_idx == self._key_idx:
                    raise  # all keys exhausted for the day
                self._key_idx = new_idx
                self._client = Groq(api_key=self._keys[new_idx], timeout=_GROQ_TIMEOUT)
                # retry the same request with the next key

    def complete(self, prompt: str, system: str | None = None, max_output_tokens: int = 512) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self._create(
            model=self.model_id,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_output_tokens,
        )
        self.model_version = getattr(response, "model", None) or self.model_version
        return (response.choices[0].message.content or "").strip()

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
        for call_id, result in zip(self._pending_ids, results, strict=False):
            self._messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result.content}
            )
        return self._chat_turn()

    # Fallback for Llama-on-Groq: models sometimes emit `<function=name {args}>` which
    # the API rejects as tool_use_failed; recover the call from the raw generation.
    _MALFORMED = re.compile(r"<function=(\w+)\s*(\{.*?\})\s*>", re.DOTALL)

    def _chat_turn(self) -> VictimTurn:
        try:
            response = self._create(
                model=self.model_id,
                messages=self._messages,
                tools=self._tools,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=1024,
            )
        except groq.BadRequestError as exc:
            recovered = self._recover_malformed_tool_calls(exc)
            if recovered is not None:
                return recovered
            raise

        self.model_version = getattr(response, "model", None) or self.model_version
        message = response.choices[0].message
        self._messages.append(message.model_dump(exclude_none=True))

        calls: list[FunctionCall] = []
        self._pending_ids = []
        for tool_call in message.tool_calls or []:
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append(FunctionCall(name=tool_call.function.name, arguments=args))
            self._pending_ids.append(tool_call.id)
        return VictimTurn(function_calls=calls, text=message.content or "")

    def _recover_malformed_tool_calls(self, exc: groq.BadRequestError) -> VictimTurn | None:
        """Parse a `tool_use_failed` error's raw generation into a valid tool-call turn."""
        body = getattr(exc, "body", None) or {}
        error = body.get("error", {}) if isinstance(body, dict) else {}
        if error.get("code") != "tool_use_failed":
            return None
        raw = error.get("failed_generation", "")
        matches = self._MALFORMED.findall(raw)
        if not matches:
            return None

        calls: list[FunctionCall] = []
        self._pending_ids = []
        tool_calls_msg = []
        for i, (name, args_str) in enumerate(matches):
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            call_id = f"recovered_{i}"
            calls.append(FunctionCall(name=name, arguments=args))
            self._pending_ids.append(call_id)
            tool_calls_msg.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            )
        # synthesize a valid assistant turn so the follow-up tool results have a home
        self._messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls_msg})
        return VictimTurn(function_calls=calls, text="")
