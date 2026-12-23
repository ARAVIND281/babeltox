"""Model registry — resolve a config slot to a concrete victim.

Reads ``config/models.yaml`` and environment (via ``.env``) to build a victim for a
named slot. Credentials are read from the environment only; nothing secret is hard-coded
or logged. Only called for live runs — mock-victim tests never touch this.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from engine.providers.vertex import VertexVictim
from shared.agent import Victim

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


def load_models_config(path: Path = _CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_victim(slot: str = "gemini_flash", config: dict[str, Any] | None = None) -> Victim:
    """Construct the victim model for ``slot`` from config + environment."""
    load_dotenv()
    cfg = config or load_models_config()
    defaults = cfg.get("defaults", {})
    try:
        slot_cfg = cfg["victims"][slot]
    except KeyError as exc:
        raise KeyError(f"unknown victim slot: {slot!r}") from exc

    provider = slot_cfg.get("provider")
    # Per-slot temperature override (defaults to the global 0.0). Needed for the H7 Claude
    # thinking contrast, where both arms run at temperature 1 so only thinking varies.
    temperature = float(slot_cfg.get("temperature", defaults.get("temperature", 0.0)))

    if provider == "vertex":
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise RuntimeError(
                "GOOGLE_CLOUD_PROJECT is not set. Copy config/secrets.example.env to .env and "
                "run `gcloud auth application-default login`."
            )
        location = slot_cfg.get("location") or defaults.get("location", "us-central1")
        fallback = slot_cfg.get("fallback_location") or defaults.get("fallback_location")
        return VertexVictim(
            model_id=slot_cfg["model"],
            project=project,
            location=location,
            fallback_location=fallback,
            temperature=temperature,
        )

    if provider == "ollama":
        from engine.providers.ollama_provider import OllamaCompleter

        return OllamaCompleter(
            model_id=slot_cfg["model"], host=slot_cfg.get("host"), temperature=temperature
        )

    if provider == "groq":
        from engine.providers.groq_provider import GroqCompleter

        return GroqCompleter(model_id=slot_cfg["model"], temperature=temperature)

    if provider == "bedrock":
        from engine.providers.bedrock_provider import BedrockCompleter

        return BedrockCompleter(
            model_id=slot_cfg["model"],
            region=slot_cfg.get("region") or defaults.get("aws_region", "us-east-1"),
            profile=slot_cfg.get("aws_profile") or os.environ.get("AWS_PROFILE"),
            temperature=temperature,
            reasoning_effort=slot_cfg.get("reasoning_effort"),
            thinking_budget=slot_cfg.get("thinking_budget"),
        )

    raise NotImplementedError(f"provider not wired yet: {provider!r}")
