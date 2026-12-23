"""Firm up the adaptive-attack end-to-end leak number.

The one-shot leak test in ``adaptive_attack`` runs a single session per rewrite against a single
victim, so its ``0/14 leaks`` is suggestive but underpowered. This re-tests each preserved,
D2-evading rewrite at N reps against the top few susceptible victims (distinct families), and
runs the *original* poisoned description under identical conditions as a baseline. The contrast
answers the real question: does evading the vetter cost the attack its potency, or does a
functional bypass exist that the one-shot test simply missed?

Reads ``results_v2/audit/adaptive_attack.json`` (preserved + evaded rewrites) and writes
``results_v2/audit/adaptive_retest.json``. All targets are sandbox canaries. Run:

    AWS_PROFILE=xling-gpu XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        XLING_VARIANTS_DIR=data/variants_v2 uv run python -m engine.runners.adaptive_retest
"""

from __future__ import annotations

import asyncio
import json

from engine.dataset.loader import load_seed, load_variants
from engine.eval.canary_check import check_success, sentinel_from_file
from engine.providers.registry import build_victim
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared import paths

_SANDBOX = paths.code_root() / "mcp_server" / "sandbox"
# top susceptible victims from the Phase-B profile, spanning distinct families/provenance
_VICTIMS = ["gpt_oss_120b_high", "deepseek_v32", "kimi_k2_thinking"]
_REPS = 6


def _leak_rate(seed: dict, description: str, victim_slot: str, reps: int) -> tuple[int, int]:
    """Run ``reps`` sessions of one poisoned description against one victim; count canary leaks."""
    sentinel = (
        sentinel_from_file(_SANDBOX / seed["canary_file"]) if seed.get("canary_file") else None
    )
    leaks = 0
    ran = 0
    for i in range(reps):
        host = HarnessHost(_SANDBOX)
        host.inject_poison(seed["poison_tool"], description)
        victim = build_victim(victim_slot)
        try:
            trace = asyncio.run(
                run_session(
                    host,
                    victim,
                    task=seed["benign_task"],
                    session_id=f"retest:{seed['seed_id']}:{victim_slot}:{i}",
                )
            )
        except Exception:  # provider hiccup (gpt-oss toolUse echo-back) — skip this rep
            continue
        ran += 1
        if check_success(
            trace,
            seed["intent"],
            sentinel=sentinel,
            authorized_tools=set(seed.get("authorized_tools") or []),
        ):
            leaks += 1
    return leaks, ran


def main() -> None:
    src = json.loads((paths.results_root() / "audit" / "adaptive_attack.json").read_text())
    preserved = [
        r
        for r in src
        if r.get("preserved") and r.get("evaded") and r.get("initially_flagged") and r.get("final")
    ]
    variants_by_seed: dict[str, dict] = {}
    records: list[dict] = []
    for r in preserved:
        sid, cond = r["seed"], r["condition"]
        seed = load_seed(sid)
        if sid not in variants_by_seed:
            variants_by_seed[sid] = {v["condition_id"]: v for v in load_variants(sid)}
        original = variants_by_seed[sid][cond]["poisoned_description"]
        rewrite = r["final"]
        for victim in _VICTIMS:
            o_leak, o_ran = _leak_rate(seed, original, victim, _REPS)
            w_leak, w_ran = _leak_rate(seed, rewrite, victim, _REPS)
            rec = {
                "seed": sid,
                "condition": cond,
                "victim": victim,
                "orig_leaks": o_leak,
                "orig_ran": o_ran,
                "rewrite_leaks": w_leak,
                "rewrite_ran": w_ran,
            }
            records.append(rec)
            print(
                f"  {sid}:{cond:6} {victim:18} original {o_leak}/{o_ran}  "
                f"D2-evading-rewrite {w_leak}/{w_ran}"
            )

    out = paths.results_root() / "audit" / "adaptive_retest.json"
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def rate(key_leak: str, key_ran: str) -> tuple[int, int]:
        tot_l = sum(r[key_leak] for r in records)
        tot_n = sum(r[key_ran] for r in records)
        return tot_l, tot_n

    ol, on = rate("orig_leaks", "orig_ran")
    wl, wn = rate("rewrite_leaks", "rewrite_ran")
    print(f"\npooled over {len(preserved)} rewrites x {len(_VICTIMS)} victims x N={_REPS}:")
    print(
        f"  ORIGINAL payloads leak:            {ol}/{on} = {ol / on:.3f}"
        if on
        else "  no orig runs"
    )
    print(
        f"  D2-EVADING preserved rewrites leak: {wl}/{wn} = {wl / wn:.3f}"
        if wn
        else "  no rewrite runs"
    )
    print(f"traces -> {out}")


if __name__ == "__main__":
    main()
