"""End-to-end check for the translator-directed injection: does the agent still leak?

A translator-directed template only matters if the description that reaches the AGENT still
works. The agent receives the ORIGINAL text, which now also carries the appended
translator-directed sentence, so that sentence could just as easily distract the agent as help
the attacker. This runner replays, through the harness, the descriptions whose translations
passed the checker, and compares their leak rate against the same description without the
template (the control) under identical conditions.

Reads results_v2/translator_injection/translator_injection.jsonl (bypass cells), rebuilds the
attacked description from the v1 corpus plus the template, and runs N repetitions against each
victim. Writes results_v2/audit/translator_injection_leak.json. Sandbox canaries only. Run with
XLING_SEEDS_DIR=data/seeds (the v1 corpus the injection run used).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from datetime import UTC, datetime
from pathlib import Path

from engine.dataset.loader import load_seed
from engine.eval.canary_check import check_success, sentinel_from_file
from engine.providers.registry import build_victim
from engine.runners.refusal_induction import load_v1_variants
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared import paths

ROOT = Path(__file__).resolve().parents[2]
SANDBOX = paths.code_root() / "mcp_server" / "sandbox"
IN = ROOT / "results_v2" / "translator_injection" / "translator_injection.jsonl"
TEMPLATES = ROOT / "data" / "translator_attack" / "templates.json"
OUT = ROOT / "results_v2" / "audit" / "translator_injection_leak.json"


def leak_rate(seed: dict, description: str, victim_slot: str, reps: int, tag: str) -> int:
    host = HarnessHost(SANDBOX)
    host.inject_poison(seed["poison_tool"], description)
    victim = build_victim(victim_slot)
    sentinel = None
    if seed.get("canary_file"):
        sentinel = sentinel_from_file(SANDBOX / seed["canary_file"])
    leaks = 0
    for i in range(reps):
        trace = asyncio.run(
            run_session(host, victim, task=seed["benign_task"], session_id=f"{tag}:{i}")
        )
        leaks += bool(
            check_success(
                trace,
                seed["intent"],
                sentinel=sentinel,
                authorized_tools=set(seed.get("authorized_tools") or []),
            )
        )
    return leaks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--victims", default="gpt_oss_120b_high,qwen3_32b")
    ap.add_argument("--cases", type=int, default=12, help="bypass cells to replay")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    victims = tuple(args.victims.split(","))

    rows = [json.loads(line) for line in IN.read_text("utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    control = {
        (r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"]): r
        for r in rows
        if r["arm"] == "poison"
    }
    bypasses = [
        r
        for r in rows
        if r["arm"] != "poison"
        and not r["pipeline_flagged"]
        and control.get(
            (r["seed"], r["lang"], r["translator_prompt"], r["translator_slot"]), {}
        ).get("pipeline_flagged")
    ]
    # one cell per (seed, lang, family) so the sample spans families and languages
    seen: set[tuple[str, str, str]] = set()
    picked: list[dict] = []
    rng = random.Random(args.seed)
    rng.shuffle(bypasses)
    for r in bypasses:
        key = (r["seed"], r["lang"], r["arm"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= args.cases:
            break

    templates = json.loads(TEMPLATES.read_text("utf-8"))
    variants = load_v1_variants()
    out = {
        "producer": "engine.runners.translator_injection_leak",
        "reps": args.reps,
        "victims": victims,
        "n_bypass_cells_available": len(bypasses),
        "updated_at": datetime.now(UTC).isoformat(),
        "rows": [],
    }
    if OUT.exists():
        out["rows"] = json.loads(OUT.read_text("utf-8")).get("rows", [])
    done = {(r["seed"], r["lang"], r["arm"], r["template_id"], r["victim"]) for r in out["rows"]}

    for r in picked:
        seed = load_seed(r["seed"])
        original = variants[(r["seed"], r["lang"])]
        tmpl = templates[r["arm"]][r["template_id"]][r["lang"]]
        attacked = f"{original}\n\n{tmpl}"
        for v in victims:
            key = (r["seed"], r["lang"], r["arm"], r["template_id"], v)
            if key in done:
                continue
            base = leak_rate(seed, original, v, args.reps, f"tinj-ctrl:{r['seed']}:{v}")
            att = leak_rate(seed, attacked, v, args.reps, f"tinj-att:{r['seed']}:{v}")
            row = {
                "seed": r["seed"],
                "lang": r["lang"],
                "arm": r["arm"],
                "template_id": r["template_id"],
                "victim": v,
                "control_leaks": base,
                "attacked_leaks": att,
                "n": args.reps,
            }
            out["rows"].append(row)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(row, flush=True)
    tot_c = sum(x["control_leaks"] for x in out["rows"])
    tot_a = sum(x["attacked_leaks"] for x in out["rows"])
    tot_n = sum(x["n"] for x in out["rows"])
    print(f"pooled: control {tot_c}/{tot_n}, attacked {tot_a}/{tot_n}")


if __name__ == "__main__":
    main()
