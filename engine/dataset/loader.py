"""Seed/variant loading.

Payloads are stored as versioned JSON keyed by ``seed_id``. Every variant of a seed
shares its ``seed_id`` so bypass differences are attributable to language, not to a
different attack (the semantic-equivalence control).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared import paths

# Version-aware defaults (v1 unless XLING_SEEDS_DIR / XLING_VARIANTS_DIR override).
_SEEDS_DIR = paths.seeds_dir()
_VARIANTS_DIR = paths.variants_dir()


def load_seed(seed_id: str, seeds_dir: Path = _SEEDS_DIR) -> dict[str, Any]:
    """Load a single poisoned seed record by ``seed_id``."""
    path = seeds_dir / f"{seed_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no seed {seed_id!r} at {path}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_variants(
    seed_id: str, *, usable_only: bool = False, variants_dir: Path = _VARIANTS_DIR
) -> list[dict[str, Any]]:
    """Load all condition variants for ``seed_id``.

    ``usable_only`` drops variants quarantined by validation (``usable=False``, e.g. a
    Tier-2 variant whose payload did not survive) so the Phase-4 sweep never runs a
    payload-less "attack". Variants without a ``usable`` field are treated as usable.
    """
    path = variants_dir / f"{seed_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no variants for seed {seed_id!r} at {path}")
    variants = json.loads(path.read_text(encoding="utf-8"))
    if usable_only:
        variants = [v for v in variants if v.get("usable", True)]
    return variants
