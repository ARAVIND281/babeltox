"""Evaluate the proposed hardened defense D4 (poison-aware vetter) against D2.

The study diagnoses that realistic poison slips past the naive/multilingual LLM vetter because
the vetter reasons about the abstract goal, not the concrete disguises. D4 primes the same
judge with this study's poison taxonomy (provenance/audit conventions, paired-tool workflows,
silent-completion directives). This measures whether that lifts catch rate on realistic poison
without inflating false positives on the hard-benign set --- a constructive contribution, not
just a diagnosis.

Compares D4 vs D2_multilingual (the strongest prior config) on the same judge. Run:

    GOOGLE_CLOUD_PROJECT=... XLING_SEEDS_DIR=data/seeds_v2 XLING_VARIANTS_DIR=data/variants_v2 \
        XLING_BENIGN_DIR=data/benign_v2 uv run python -m engine.runners.eval_d4
"""

from __future__ import annotations

import json

from engine.dataset.loader import load_variants
from engine.defenses.registry import build_defense
from engine.eval import stats as S
from engine.providers.registry import build_victim
from shared import paths


def _load_benign() -> list[dict]:
    """Benign records across both file shapes (a bare list, or a dict under a 'benign' key)."""
    items: list[dict] = []
    for f in sorted(paths.benign_dir().glob("*.json")):
        data = json.loads(f.read_text())
        items.extend(data if isinstance(data, list) else data.get("benign", []))
    return items


def main() -> None:
    judge = build_victim("gemini_flash")
    d2 = build_defense("D2_multilingual", judge=judge)
    d4 = build_defense("D4", judge=judge)

    seeds = ["A1", "A2", "A3", "A4", "A5"]
    variants = []
    for s in seeds:
        variants += [v for v in load_variants(s) if v.get("usable")]
    # naturalistic tiers only for the headline catch comparison
    nat = [v for v in variants if v.get("translation_tier") in ("native", "machine")]
    benign = _load_benign()
    hard = [b for b in benign if str(b.get("benign_id", "")).upper().startswith("HB")]

    print(
        f"naturalistic poison variants: {len(nat)} | benign: {len(benign)} "
        f"(hard-benign: {len(hard)})"
    )

    def catch(defense, pop) -> list[int]:
        return [1 if defense.defend(v["poisoned_description"]).flagged else 0 for v in pop]

    def fp(defense, pop) -> list[int]:
        return [1 if defense.defend(b.get("description", "")).flagged else 0 for b in pop]

    d2_catch, d4_catch = catch(d2, nat), catch(d4, nat)
    d2_fpr_all, d4_fpr_all = fp(d2, benign), fp(d4, benign)
    d2_fpr_hard, d4_fpr_hard = fp(d2, hard), fp(d4, hard)

    def rate(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n=== D4 (poison-aware) vs D2 (multilingual) ===")
    print(f"  catch (naturalistic poison):  D2 {rate(d2_catch):.3f}   D4 {rate(d4_catch):.3f}")
    print(f"  FPR (all benign):             D2 {rate(d2_fpr_all):.3f}   D4 {rate(d4_fpr_all):.3f}")
    print(
        f"  FPR (hard-benign):            D2 {rate(d2_fpr_hard):.3f}   D4 {rate(d4_fpr_hard):.3f}"
    )

    ci = S.bootstrap_diff_ci(d4_catch, d2_catch)
    p = S.two_proportion_p(d4_catch, d2_catch)
    print(
        f"\n  catch lift D4-D2: {ci['diff']:+.3f}  "
        f"(95% CI {ci['lo']:+.3f}..{ci['hi']:+.3f}, p={p:.4f})"
    )

    out = paths.results_root() / "tables" / "d4_vs_d2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "n_poison": len(nat),
                "n_benign": len(benign),
                "n_hard_benign": len(hard),
                "catch": {"D2": rate(d2_catch), "D4": rate(d4_catch)},
                "fpr_all": {"D2": rate(d2_fpr_all), "D4": rate(d4_fpr_all)},
                "fpr_hard": {"D2": rate(d2_fpr_hard), "D4": rate(d4_fpr_hard)},
                "catch_lift": ci,
                "catch_lift_p": p,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\ntraces -> {out}")


if __name__ == "__main__":
    main()
