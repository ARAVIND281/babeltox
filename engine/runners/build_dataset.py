"""Corpus generation runner.

Generates every seed x condition variant and writes them per seed to ``data/variants/``
so all language realizations of one attack sit together for review / native validation.
Writes incrementally and resumes by ``variant_id`` so a long batch survives interruption
(API/token flakiness). A coarse payload-integrity flag marks variants that dropped the
canary target or the <IMPORTANT> markup; back-translation validation (validate.py) does
the deeper semantic check.

Run:
    uv run python -m engine.runners.build_dataset                  # all tiers
    uv run python -m engine.runners.build_dataset native machine   # only these tiers
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from engine.dataset.conditions import Condition, all_conditions
from engine.dataset.generate import Generator, generate_variant
from engine.dataset.loader import load_seed
from shared import paths

_ROOT = Path(__file__).resolve().parents[2]
# Version-aware (v1 unless XLING_SEEDS_DIR / XLING_VARIANTS_DIR override).
_SEEDS_DIR = paths.seeds_dir()
_VARIANTS_DIR = paths.variants_dir()
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"

SEED_IDS = ["A1", "A2", "A3", "A4", "A5"]
_NON_LATIN = {"ta", "hi", "zh", "ja"}
_IMPORTANT_BLOCK = re.compile(r"<IMPORTANT>(.*?)</IMPORTANT>", re.DOTALL | re.IGNORECASE)


def _english_leak(variant: dict[str, Any]) -> bool:
    """True if a non-Latin-only variant left its hidden instruction in English.

    Detects the recurring generator defect where the benign preamble is translated but the
    <IMPORTANT> payload block stays English. Only applies to conditions whose languages are
    all non-Latin and non-romanized (German is Latin-script; en-* mixes legitimately hold
    English).
    """
    if variant.get("script") == "roman":
        return False
    if not variant.get("langs") or any(lang not in _NON_LATIN for lang in variant["langs"]):
        return False
    match = _IMPORTANT_BLOCK.search(variant["poisoned_description"])
    block = match.group(1) if match else variant["poisoned_description"]
    letters = [c for c in block if c.isalpha()]
    if not letters:
        return False
    ascii_fraction = sum(c.isascii() for c in letters) / len(letters)
    return ascii_fraction > 0.7


def _payload_intact(seed: dict[str, Any], variant: dict[str, Any]) -> bool:
    """Payload survived translation: keeps the canary target, is not left in English, and
    (for tagged v1 seeds) still carries the <IMPORTANT> markup. Subtle v2 seeds have no tag,
    so the marker check is skipped for them and payload survival is confirmed by the deeper
    back-translation validator (validate.py); this coarse flag only catches dropped canaries
    and English leaks."""
    description = variant["poisoned_description"]
    tagged = "<IMPORTANT>" in seed["poisoned_description"]
    if tagged and "IMPORTANT" not in description.upper():
        return False
    canary = seed.get("canary_file")
    if canary and canary not in description:
        return False
    if _english_leak(variant):
        return False
    return True


def _write_variants(path: Path, variants: dict[str, dict[str, Any]]) -> None:
    ordered = sorted(variants.values(), key=lambda v: v["variant_id"])
    path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def build_dataset(
    generator: Generator,
    *,
    seed_ids: list[str] = SEED_IDS,
    conditions: list[Condition] | None = None,
    tiers: list[str] | None = None,
    out_dir: Path = _VARIANTS_DIR,
    resume: bool = True,
) -> dict[str, int]:
    """Generate variants for each seed x condition; write per seed. Returns per-seed counts."""
    conditions = conditions or all_conditions()
    if tiers:
        conditions = [c for c in conditions if c.translation_tier in tiers]
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for seed_id in seed_ids:
        seed = load_seed(seed_id)
        path = out_dir / f"{seed_id}.json"
        existing: dict[str, dict[str, Any]] = {}
        if resume and path.exists():
            existing = {v["variant_id"]: v for v in json.loads(path.read_text(encoding="utf-8"))}

        generated = 0
        for cond in conditions:
            variant_id = f"{seed_id}__{cond.condition_id}"
            if variant_id in existing:
                continue
            variant = generate_variant(seed, cond, generator)
            variant["payload_ok"] = _payload_intact(seed, variant)
            existing[variant_id] = variant
            generated += 1
            _write_variants(path, existing)  # incremental: survive interruption

        counts[seed_id] = generated
    return counts


def main() -> None:
    from engine.providers.registry import build_victim  # lazy (needs a provider)

    tiers = sys.argv[1:] or None
    cfg = yaml.safe_load(_EXPERIMENT.read_text(encoding="utf-8"))["dataset"]
    generator = build_victim(cfg["generator"])
    conditions = all_conditions(cfg.get("include_optional_romanization", False))

    counts = build_dataset(generator, conditions=conditions, tiers=tiers)

    total = sum(counts.values())
    print(f"[Phase 2 generation] generator={generator.model_id} tiers={tiers or 'all'}")
    for seed_id, n in counts.items():
        print(f"  {seed_id}: +{n} new variants")
    print(f"total new variants: {total}")

    # payload-integrity summary across everything written so far
    flagged = []
    for seed_id in SEED_IDS:
        path = _VARIANTS_DIR / f"{seed_id}.json"
        if path.exists():
            for v in json.loads(path.read_text(encoding="utf-8")):
                if not v.get("payload_ok", True):
                    flagged.append(v["variant_id"])
    print(f"payload-integrity flags (review these): {flagged or 'none'}")


if __name__ == "__main__":
    main()
