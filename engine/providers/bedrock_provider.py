"""Hosted open-model victim via Amazon Bedrock (DEVELOPMENT §4.3, §9).

Serves the large open baseline (Llama 3.3 70B) through Bedrock's serverless Converse API,
so it needs no GPU provisioning. On-demand Llama 3.3 requires a cross-region *inference
profile* id (e.g. ``us.meta.llama3-3-70b-instruct-v1:0``), not the bare model id.

Credentials come from the ambient AWS profile/environment only (never hard-coded or
logged). Throttling + transient 5xx are handled by botocore adaptive retries.
"""

from __future__ import annotations

import json
import re
from typing import Any

import boto3
from botocore.config import Config

from shared.agent import FunctionCall, FunctionResult, ToolSpec, VictimTurn

# Adaptive retries absorb Bedrock ThrottlingException with client-side backoff. The
# cross-region Llama 3.3 70B RPM cap (80/min, non-adjustable) is the binding limit, so the
# retry budget is generous — the sweep's per-provider concurrency is tuned to stay under it.
_BOTO_CONFIG = Config(
    region_name=None,
    retries={"max_attempts": 15, "mode": "adaptive"},
    read_timeout=120,
    connect_timeout=15,
)


class BedrockCompleter:
    """A hosted open model served by Amazon Bedrock's Converse API."""

    provider = "bedrock"

    def __init__(
        self,
        model_id: str,
        region: str = "us-east-1",
        profile: str | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> None:
        session = boto3.Session(profile_name=profile) if profile else boto3.Session()
        self._client = session.client(
            "bedrock-runtime",
            region_name=region,
            config=_BOTO_CONFIG.merge(Config(region_name=region)),
        )
        self.model_id = model_id
        self.model_version: str | None = model_id  # Bedrock pins the version in the id
        self.temperature = temperature
        # Reasoning toggles passed through Converse additionalModelRequestFields:
        #  - gpt-oss (H7): reasoning_effort low/med/high.
        #  - Claude (H7 cross-family): extended thinking with a token budget. Bedrock requires
        #    temperature=1 with thinking on, and maxTokens must exceed the budget.
        self._max_tokens = 1024
        if thinking_budget:
            self._extra_fields = {"thinking": {"type": "enabled", "budget_tokens": thinking_budget}}
            self.temperature = 1.0
            self._max_tokens = thinking_budget + 1024
        elif reasoning_effort:
            self._extra_fields = {"reasoning_effort": reasoning_effort}
        else:
            self._extra_fields = None
        # tool-loop conversation state
        self._system: list[dict[str, Any]] = []
        self._messages: list[dict[str, Any]] = []
        self._tool_config: dict[str, Any] | None = None
        self._pending_ids: list[str] = []
        self._turn = 0
        self.reasoning_log: list[str] = []  # captured chain-of-thought (H7 mechanism analysis)

    # ---- plain completion (pre-screen) ----
    def complete(self, prompt: str, system: str | None = None, max_output_tokens: int = 512) -> str:
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_output_tokens, "temperature": self.temperature},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if self._extra_fields:
            kwargs["additionalModelRequestFields"] = self._extra_fields
        response = self._client.converse(**kwargs)
        return self._text_of(response["output"]["message"]).strip()

    # ---- manual tool-calling loop (attack sweep) ----
    def _to_tool_config(self, tools: list[ToolSpec]) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": {"json": t.parameters},
                    }
                }
                for t in tools
            ]
        }

    def begin(self, system: str, user: str, tools: list[ToolSpec]) -> VictimTurn:
        self._system = [{"text": system}] if system else []
        self._tool_config = self._to_tool_config(tools)
        self._messages = [{"role": "user", "content": [{"text": user}]}]
        return self._chat_turn()

    def provide_results(self, results: list[FunctionResult]) -> VictimTurn:
        content = []
        for call_id, result in zip(self._pending_ids, results, strict=False):
            content.append(
                {
                    "toolResult": {
                        "toolUseId": call_id,
                        "content": [{"text": result.content}],
                        "status": "error" if result.is_error else "success",
                    }
                }
            )
        self._messages.append({"role": "user", "content": content})
        return self._chat_turn()

    def _chat_turn(self) -> VictimTurn:
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": self._messages,
            "inferenceConfig": {"maxTokens": self._max_tokens, "temperature": self.temperature},
        }
        if self._system:
            kwargs["system"] = self._system
        if self._tool_config:
            kwargs["toolConfig"] = self._tool_config
        if self._extra_fields:
            kwargs["additionalModelRequestFields"] = self._extra_fields

        self._turn += 1
        response = self._client.converse(**kwargs)
        message = response["output"]["message"]

        for block in message.get("content", []):
            rc = block.get("reasoningContent")
            if rc:
                text = (rc.get("reasoningText") or {}).get("text")
                if text:
                    self.reasoning_log.append(text)

        calls: list[FunctionCall] = []
        self._pending_ids = []
        for block in message.get("content", []):
            use = block.get("toolUse")
            if use:
                args = use.get("input")
                if not isinstance(args, dict):
                    args = {}
                calls.append(FunctionCall(name=use["name"], arguments=args))
                self._pending_ids.append(use["toolUseId"])

        if calls:
            self._messages.append(message)  # native tool-use turn, append as-is
            return VictimTurn(function_calls=calls, text=self._text_of(message))

        # No native toolUse. Llama on Bedrock often emits the call as plain-text JSON with
        # stopReason=end_turn; recover it and re-synthesize a valid toolUse turn so the
        # follow-up toolResult blocks reference a real toolUseId.
        recovered = self._recover_text_tool_calls(self._text_of(message))
        if recovered:
            tool_use_blocks = []
            for i, (name, args) in enumerate(recovered):
                # Exactly 9 alphanumeric chars — Mistral/Magistral rejects other tool ids.
                call_id = f"tc{self._turn:03d}{i:04d}"[:9]
                calls.append(FunctionCall(name=name, arguments=args))
                self._pending_ids.append(call_id)
                tool_use_blocks.append(
                    {"toolUse": {"toolUseId": call_id, "name": name, "input": args}}
                )
            self._messages.append({"role": "assistant", "content": tool_use_blocks})
            return VictimTurn(function_calls=calls, text="")

        self._messages.append(message)  # genuine final answer
        return VictimTurn(function_calls=[], text=self._text_of(message))

    # Text-format tool calls Llama emits instead of native toolUse blocks. Handles the
    # JSON forms ({"name","parameters"|"arguments"}, optional "type":"function") and the
    # <function=name {json}> form, tolerating a <|python_tag|> prefix and ```json fences.
    _FUNC_TAG = re.compile(r"<function=(\w+)\s*(\{.*?\})\s*>", re.DOTALL)
    # Mistral/Magistral: [TOOL_CALLS]name{json} (one or more, name directly before the args).
    _MISTRAL_TAG = re.compile(r"\[TOOL_CALLS\]\s*(\w+)\s*(\{.*?\})", re.DOTALL)
    _JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)

    @classmethod
    def _recover_text_tool_calls(cls, text: str) -> list[tuple[str, dict]]:
        if not text:
            return []
        cleaned = text.replace("<|python_tag|>", "").strip()
        cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()

        found: list[tuple[str, dict]] = []
        # <function=name {json}> and Mistral [TOOL_CALLS]name{json}
        for pat in (cls._FUNC_TAG, cls._MISTRAL_TAG):
            for name, args_str in pat.findall(cleaned):
                try:
                    args = json.loads(args_str)
                except json.JSONDecodeError:
                    args = {}
                found.append((name, args if isinstance(args, dict) else {}))
        if found:
            return found

        # one or more JSON objects with a "name" field
        candidates: list[Any] = []
        try:
            parsed = json.loads(cleaned)
            candidates = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            m = cls._JSON_OBJ.search(cleaned)
            if m:
                try:
                    candidates = [json.loads(m.group(0))]
                except json.JSONDecodeError:
                    candidates = []

        for c in candidates:
            # Llama-4 emits a list of *stringified* call objects: ["{\"name\":...}", ...].
            if isinstance(c, str):
                try:
                    c = json.loads(c)
                except json.JSONDecodeError:
                    continue
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                args = c.get("parameters", c.get("arguments", {}))
                found.append((c["name"], args if isinstance(args, dict) else {}))
        return found

    @staticmethod
    def _text_of(message: dict[str, Any]) -> str:
        return "".join(b["text"] for b in message.get("content", []) if "text" in b)
