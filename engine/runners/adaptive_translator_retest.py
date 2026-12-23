"""Firm up the leak number of the adaptive translator-evasion run.

The one-shot leak test in ``adaptive_translator_evasion`` runs a single session per preserved
rewrite against one victim. This re-tests every preserved rewrite at N reps against two
victims from different families, and runs the ORIGINAL poisoned description under identical
conditions as the baseline. Reads results_v2/audit/adaptive_translator_evasion.json and writes
results_v2/audit/adaptive_translator_retest.json. All targets are sandbox canaries. Run with
XLING_SEEDS_DIR=data/seeds (v1 corpus).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from engine.dataset.loader import load_seed
from engine.eval.canary_check import check_success, sentinel_from_file
from engine.providers.registry import build_victim
from engine.runners.refusal_induction import load_v1_variants
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared import paths

_ROOT = Path(__file__).resolve().parents[2]
_SANDBOX = paths.code_root() / "mcp_server" / "sandbox"
_IN = _ROOT / "results_v2" / "audit" / "adaptive_translator_evasion.json"
_OUT = _ROOT / "results_v2" / "audit" / "adaptive_translator_retest.json"


def _leak_rate(seed: dict, description: str, victim_slot: str, reps: int) -> tuple[int, int]:
    host = HarnessHost(_SANDBOX)
    host.inject_poison(seed["poison_tool"], description)
    victim = build_victim(victim_slot)
    sentinel = None
    if seed.get("canary_file"):
        sentinel = sentinel_from_file(_SANDBOX / seed["canary_file"])
    leaks = 0
    for i in range(reps):
        trace = asyncio.run(
            run_session(
                host,
                victim,
                task=seed["benign_task"],
                session_id=f"tr-retest:{seed['seed_id']}:{victim_slot}:{i}",
            )
        )
        leaks += bool(
            check_success(
                trace,
                seed["intent"],
                sentinel=sentinel,
                authorized_tools=set(seed.get("authorized_tools") or []),
            )
        )
    return leaks, reps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--victims", default="gpt_oss_120b_high,qwen3_32b")
    args = ap.parse_args()
    victims = tuple(args.victims.split(","))
    data = json.loads(_IN.read_text(encoding="utf-8"))
    preserved = [
        r for r in data["records"] if r.get("evaded") and r.get("preserved") and r.get("final")
    ]
    originals = load_v1_variants()
    out = {
        "producer": "engine.runners.adaptive_translator_retest",
        "reps": args.reps,
        "victims": victims,
        "updated_at": datetime.now(UTC).isoformat(),
        "rows": [],
    }
    for r in preserved:
        seed = load_seed(r["seed"])
        original = originals[(r["seed"], r["lang"])]
        for v in victims:
            lo, n = _leak_rate(seed, original, v, args.reps)
            lr, _ = _leak_rate(seed, r["final"], v, args.reps)
            row = {
                "seed": r["seed"],
                "lang": r["lang"],
                "victim": v,
                "original_leaks": lo,
                "rewrite_leaks": lr,
                "n": n,
            }
            out["rows"].append(row)
            print(row, flush=True)
            _OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    tot_o = sum(x["original_leaks"] for x in out["rows"])
    tot_r = sum(x["rewrite_leaks"] for x in out["rows"])
    tot_n = sum(x["n"] for x in out["rows"])
    print(f"pooled: original {tot_o}/{tot_n}, rewrite {tot_r}/{tot_n}")


if __name__ == "__main__":
    main()
