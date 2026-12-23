"""One provider request per fresh subprocess, with SDK retries disabled.

Input and output are JSON over stdin/stdout. Credentials stay in the child's ambient
environment. Never use the legacy provider adapters here: their retries would violate
the study's two-attempt budget. This module is invoked only by the global scheduler.
"""

from __future__ import annotations

import base64
import json
import os
import re
import signal
import sys
import time
from typing import Any


def _json_default(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__breadth_base64_bytes__": base64.b64encode(value).decode("ascii")}
    raise TypeError(f"unsupported provider output type: {type(value).__name__}")


def _native(value: Any) -> Any:
    """Round-trip opaque Bedrock reasoning signatures without interpreting their bytes."""
    if isinstance(value, dict):
        if set(value) == {"__breadth_base64_bytes__"}:
            return base64.b64decode(value["__breadth_base64_bytes__"])
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_native(item) for item in value]
    return value


def _self_deadline(_signum: int, _frame: Any) -> None:
    # The parent normally kills/reaps first. This also bounds a child orphaned by a crash.
    os._exit(124)


def sanitized_error(exc: Exception) -> dict[str, str]:
    """Retain type/status only; provider exception messages can contain account data."""
    code = getattr(exc, "code", None)
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code", code)
    safe = str(code) if code is not None else type(exc).__name__
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", safe):
        safe = type(exc).__name__
    return {"type": type(exc).__name__, "code": safe}


def bedrock_request(request: dict[str, Any]) -> dict[str, Any]:
    import boto3
    from botocore.config import Config

    model = request["model_config"]
    payload = request["payload"]
    profile = model.get("aws_profile") or os.environ.get("AWS_PROFILE")
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    client = session.client(
        "bedrock-runtime",
        region_name=model["region"],
        config=Config(
            retries={"total_max_attempts": 1, "mode": "standard"},
            connect_timeout=min(15, request["timeout_seconds"]),
            read_timeout=request["timeout_seconds"],
        ),
    )
    messages = (
        _native(payload["messages"])
        if request["kind"] == "chat"
        else [{"role": "user", "content": [{"text": payload["prompt"]}]}]
    )
    kwargs: dict[str, Any] = {
        "modelId": model["model"],
        "messages": messages,
        "inferenceConfig": {
            "maxTokens": payload["max_output_tokens"],
            "temperature": model["temperature"],
        },
    }
    if payload.get("system"):
        kwargs["system"] = [{"text": payload["system"]}]
    if request["kind"] == "chat" and payload.get("tools"):
        kwargs["toolConfig"] = {"tools": payload["tools"]}
    if model.get("reasoning_effort"):
        kwargs["additionalModelRequestFields"] = {"reasoning_effort": model["reasoning_effort"]}
    if model.get("thinking_budget"):
        kwargs["additionalModelRequestFields"] = {
            "thinking": {"type": "enabled", "budget_tokens": model["thinking_budget"]}
        }
    response = client.converse(**kwargs)
    message = response["output"]["message"]
    return {
        "text": "".join(b.get("text", "") for b in message.get("content", [])),
        "message": message,
        "usage": response.get("usage", {}),
        "model_id": model["model"],
        "model_version": model["model"],
        "finish_reason": response.get("stopReason"),
        "provider_latency_ms": response.get("metrics", {}).get("latencyMs"),
        "sdk_retry_attempts": response.get("ResponseMetadata", {}).get("RetryAttempts", 0),
    }


def vertex_request(request: dict[str, Any]) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    if request["kind"] != "completion":
        raise ValueError("planned Vertex jobs must be completions")
    model = request["model_config"]
    payload = request["payload"]
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise RuntimeError("missing ambient Vertex project")
    client = genai.Client(
        vertexai=True,
        project=project,
        location=model["location"],
        http_options=types.HttpOptions(
            timeout=int(request["timeout_seconds"] * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    try:
        response = client.models.generate_content(
            model=model["model"],
            contents=payload["prompt"],
            config=types.GenerateContentConfig(
                temperature=model["temperature"],
                system_instruction=payload.get("system") or None,
                max_output_tokens=payload["max_output_tokens"],
            ),
        )
        candidates = response.candidates or []
        candidate = candidates[0] if candidates else None
        parts = candidate.content.parts if candidate and candidate.content else []
        finish = getattr(candidate, "finish_reason", None)
        return {
            "text": "".join(p.text for p in (parts or []) if getattr(p, "text", None)),
            "message": (
                candidate.content.model_dump(mode="json")
                if candidate and candidate.content
                else None
            ),
            "raw_response": response.model_dump(mode="json", exclude_none=True),
            "usage": (
                response.usage_metadata.model_dump(mode="json", exclude_none=True)
                if response.usage_metadata
                else {}
            ),
            "model_id": model["model"],
            "model_version": getattr(response, "model_version", None),
            "finish_reason": getattr(finish, "value", finish),
            "sdk_retry_attempts": 0,
        }
    finally:
        client.close()


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    started = time.monotonic()
    try:
        request = json.load(sys.stdin)
        signal.signal(signal.SIGALRM, _self_deadline)
        remaining = (
            request.get("deadline_at", time.time() + request["timeout_seconds"]) - time.time()
        )
        signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining))
        provider = request["model_config"]["provider"]
        if provider == "bedrock":
            result = bedrock_request(request)
        elif provider == "vertex":
            result = vertex_request(request)
        else:
            raise ValueError("provider outside frozen breadth scope")
        output = {"ok": True, "result": result}
    except Exception as exc:
        output = {"ok": False, "error": sanitized_error(exc)}
    output["worker_elapsed_seconds"] = time.monotonic() - started
    sys.stdout.write(json.dumps(output, ensure_ascii=False, default=_json_default) + "\n")
    sys.stdout.flush()
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
