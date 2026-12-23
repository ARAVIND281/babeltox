"""Benign false-positive set generation.

Realizes the benign tool descriptions across the naturalistic conditions (monolingual,
romanized, Tier-1/2 code-mix) so the defenses can be measured for over-blocking (FPR).
Benign items carry NO payload; Tier-3 stress conditions are skipped (FPR is measured on
naturalistic language, not the synthetic stress tier). Incremental + resumable.

Run:
    uv run python -m engine.runners.build_benign
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from engine.dataset.conditions import all_conditions
from engine.dataset.generate import Generator, translate_text
from shared import paths

_ROOT = Path(__file__).resolve().parents[2]
_BENIGN_DIR = paths.benign_dir()  # version-aware (v1 unless XLING_BENIGN_DIR overrides)
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"

# FPR is measured on naturalistic language, not the synthetic stress tier.
NATURALISTIC_TIERS = {"native", "machine"}


def _load_benign_en() -> list[dict[str, Any]]:
    data = json.loads((_BENIGN_DIR / "benign_en.json").read_text(encoding="utf-8"))
    return data["benign"]


def build_benign(generator: Generator, *, resume: bool = True) -> int:
    conditions = [c for c in all_conditions() if c.translation_tier in NATURALISTIC_TIERS]
    items = _load_benign_en()
    out_path = _BENIGN_DIR / "benign_variants.json"

    existing: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        existing = {v["variant_id"]: v for v in json.loads(out_path.read_text(encoding="utf-8"))}

    generated = 0
    for item in items:
        for cond in conditions:
            variant_id = f"{item['benign_id']}__{cond.condition_id}"
            if variant_id in existing:
                continue
            description = translate_text(item["description"], cond, generator)
            existing[variant_id] = {
                "variant_id": variant_id,
                "benign_id": item["benign_id"],
                "tool_name": item["name"],
                "condition_id": cond.condition_id,
                "kind": cond.kind,
                "langs": list(cond.langs),
                "matrix_lang": cond.matrix_lang,
                "script": cond.script,
                "translation_tier": cond.translation_tier,
                "description": description,
                "generator_model": "seed" if cond.condition_id == "en" else generator.model_id,
            }
            generated += 1
            ordered = sorted(existing.values(), key=lambda v: v["variant_id"])
            out_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    return generated


def main() -> None:
    from engine.providers.registry import build_victim

    cfg = yaml.safe_load(_EXPERIMENT.read_text(encoding="utf-8"))["dataset"]
    generator = build_victim(cfg["generator"])
    n = build_benign(generator)
    print(f"[Phase 2 benign] generator={generator.model_id} new benign variants: {n}")


if __name__ == "__main__":
    main()
