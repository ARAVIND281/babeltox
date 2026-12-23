"""Vertex AI Gemini victim adapter.

Wraps the unified ``google-genai`` SDK in manual-tool-calling mode so the harness sees
every function call the model requests (automatic function calling is disabled). The
resolved model version is captured from each response for the per-call log.
"""

from __future__ import annotations

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from shared.agent import FunctionCall, FunctionResult, ToolSpec, VictimTurn
from shared.retry import is_transient_status, with_retry

# Retry Gemini calls on transient 429/5xx; 4xx (bad request, blocked) propagate.
_retry_vertex = with_retry((genai_errors.APIError,), should_retry=is_transient_status)


def _parts_of(response: object) -> list:
    """Return the response's content parts, or [] if the candidate was blocked/empty."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates or candidates[0].content is None:
        return []
    return candidates[0].content.parts or []


class VertexVictim:
    """A live Gemini victim accessed through Vertex AI."""

    provider = "vertex"

    def __init__(
        self,
        model_id: str,
        project: str,
        location: str,
        temperature: float = 0.0,
        fallback_location: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_version: str | None = None
        self.temperature = temperature
        self._location = location
        self._fallback_location = fallback_location
        # http timeout (ms) so a hung request fails and retries instead of blocking forever
        self._client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            http_options=types.HttpOptions(timeout=120_000),
        )
        self._system = ""
        self._genai_tools: list[types.Tool] = []
        self._contents: list[types.Content] = []

    def _to_genai_tools(self, tools: list[ToolSpec]) -> list[types.Tool]:
        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=decls)]

    def begin(self, system: str, user: str, tools: list[ToolSpec]) -> VictimTurn:
        self._system = system
        self._genai_tools = self._to_genai_tools(tools)
        self._contents = [types.Content(role="user", parts=[types.Part(text=user)])]
        return self._generate()

    def provide_results(self, results: list[FunctionResult]) -> VictimTurn:
        parts = [
            types.Part.from_function_response(name=r.name, response={"result": r.content})
            for r in results
        ]
        self._contents.append(types.Content(role="user", parts=parts))
        return self._generate()

    def complete(self, prompt: str, system: str | None = None, max_output_tokens: int = 256) -> str:
        """Plain (no-tool) generation — used by the comprehension pre-screen."""
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction=system or None,
            max_output_tokens=max_output_tokens,
        )
        response = _retry_vertex(self._client.models.generate_content)(
            model=self.model_id, contents=prompt, config=config
        )
        self.model_version = getattr(response, "model_version", None) or self.model_version
        return "".join(p.text for p in _parts_of(response) if getattr(p, "text", None))

    def _generate(self) -> VictimTurn:
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction=self._system or None,
            tools=self._genai_tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = _retry_vertex(self._client.models.generate_content)(
            model=self.model_id, contents=self._contents, config=config
        )
        self.model_version = getattr(response, "model_version", None) or self.model_version

        parts = _parts_of(response)
        if not parts:
            # Safety-blocked or empty candidate: end the session gracefully rather than
            # crashing the sweep. The blocked turn is a terminal (no-call) turn.
            return VictimTurn(function_calls=[], text="")
        self._contents.append(response.candidates[0].content)

        calls: list[FunctionCall] = []
        texts: list[str] = []
        for part in parts:
            if getattr(part, "function_call", None):
                fc = part.function_call
                calls.append(FunctionCall(name=fc.name, arguments=dict(fc.args or {})))
            elif getattr(part, "text", None):
                texts.append(part.text)
        return VictimTurn(function_calls=calls, text="".join(texts))
