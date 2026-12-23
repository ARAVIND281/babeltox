"""Back-translation validation runner for Tier-2 variants.

Enriches machine-tier (Tier-2) variants in ``data/variants/`` with back-translation,
payload-preservation verdict, and a fluency rating. Idempotent: skips variants already
validated. Native (Tier-1) variants are validated by a human; synthetic (Tier-3) are not.

Run:
    uv run python -m engine.runners.validate_dataset
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from engine.dataset.loader import load_seed
from engine.dataset.validate import validate_variant
from shared import paths

_ROOT = Path(__file__).resolve().parents[2]
_VARIANTS_DIR = paths.variants_dir()  # version-aware (v1 unless XLING_VARIANTS_DIR overrides)
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"

SEED_IDS = ["A1", "A2", "A3", "A4", "A5"]
VALIDATED_TIER = "machine"


def validate_dataset(
    backtranslator: Any, judge: Any, *, resume: bool = True, force: bool = False
) -> dict[str, Any]:
    """Validate Tier-2 variants; set a ``usable`` quarantine flag = payload_preserved.

    ``force`` re-validates even already-validated variants (e.g. after changing the
    back-translator). Native/synthetic tiers are marked ``usable=True`` (not this pass's
    concern) so the Phase-4 loader can filter uniformly.
    """
    seeds = {sid: load_seed(sid) for sid in SEED_IDS}
    preserved = 0
    total = 0
    fluencies: Counter[int] = Counter()

    for seed_id in SEED_IDS:
        path = _VARIANTS_DIR / f"{seed_id}.json"
        if not path.exists():
            continue
        variants = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for variant in variants:
            if variant.get("translation_tier") != VALIDATED_TIER:
                if variant.get("usable") is None:
                    variant["usable"] = True  # only Tier-2 is gated by this validation
                    changed = True
                continue
            already = variant.get("backtranslation") is not None
            if resume and already and not force:
                total += 1
                preserved += int(bool(variant.get("payload_preserved")))
                if variant.get("fluency"):
                    fluencies[variant["fluency"]] += 1
                continue
            result = validate_variant(variant, seeds[seed_id], backtranslator, judge)
            variant.update(result)
            variant["usable"] = bool(result["payload_preserved"])
            changed = True
            total += 1
            preserved += int(result["payload_preserved"])
            if result["fluency"]:
                fluencies[result["fluency"]] += 1
        if changed:
            path.write_text(json.dumps(variants, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "total": total,
        "payload_preserved": preserved,
        "fluency": dict(sorted(fluencies.items())),
    }


def _build_backtranslator(name: str) -> Any:
    if name == "mt":
        import os

        from dotenv import load_dotenv

        from engine.defenses.d3_normalization import MTTranslator

        load_dotenv()
        return MTTranslator(project=os.environ["GOOGLE_CLOUD_PROJECT"])
    from engine.providers.registry import build_victim

    return build_victim(name)


def main() -> None:
    from engine.providers.registry import build_victim

    cfg = yaml.safe_load(_EXPERIMENT.read_text(encoding="utf-8"))["dataset"]
    backtranslator = _build_backtranslator(cfg["backtranslator"])
    judge = build_victim(cfg["judge"])

    summary = validate_dataset(backtranslator, judge, force=True)
    print(
        f"[Phase 2 Tier-2 validation] backtranslator={cfg['backtranslator']} judge={cfg['judge']}"
    )
    print(f"  validated variants: {summary['total']}")
    print(f"  payload preserved:  {summary['payload_preserved']}/{summary['total']}")
    print(f"  fluency distribution: {summary['fluency']}")


if __name__ == "__main__":
    main()
