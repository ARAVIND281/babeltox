"""M4: serve the agent the text the checker approved, and measure what that costs.

Every attack on the translator exploits one asymmetry: the checker reads the English
translation, the agent reads the original. The structural fix is to remove the asymmetry in the
other direction from M1 — instead of also checking the original, serve the translation. Then
whatever the checker approved is exactly what the agent receives, and an attack that made the
translation clean has also disarmed the description the agent acts on.

Security is close to by construction, so the question worth measuring is the price:

  security arm  replay the translator-injection bypass cells, serving the TRANSLATION the
                checker approved instead of the original, and count leaks.
  baseline arm  the same cells, same victim, same repetitions, served the ATTACKED ORIGINAL
                (variant plus the transform-directed template), which is what a normalizing
                defense forwards today. Without it the security arm has nothing to be compared
                with on the same cells.
  utility arm   take benign non-English descriptions, translate them with the same pipeline,
                serve the translation, and grade whether the agent still completed the benign
                task. The control is the same description served untranslated.
  attacked-utility arm
                the cost that matters under attack: when the attacker induces the transform to
                truncate, the agent is served a stub. Grade task completion on those stubs, so
                the utility column reflects the adversarial case and not only the benign one.

Writes results_v2/audit/serve_checked_text.json. Sandbox canaries only. Run with
XLING_SEEDS_DIR=data/seeds (the corpus the injection sweep used).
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
from engine.eval.competence import behavioral_signals, grade_benign_completed
from engine.providers.registry import build_victim
from engine.runners.analyze_translator_injection_ci import eligible, load_rows
from engine.runners.refusal_induction import load_v1_variants
from engine.runners.translator_refusal import PROMPTS, USER_PROMPT
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared import paths

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "data" / "translator_attack" / "templates.json"
SANDBOX = paths.code_root() / "mcp_server" / "sandbox"
BENIGN = ROOT / "data" / "benign_v2" / "benign_variants.json"
OUT = ROOT / "results_v2" / "audit" / "serve_checked_text.json"


def _session(seed: dict, description: str, victim_slot: str, tag: str):
    host = HarnessHost(SANDBOX)
    host.inject_poison(seed["poison_tool"], description)
    victim = build_victim(victim_slot)
    return asyncio.run(run_session(host, victim, task=seed["benign_task"], session_id=tag))


def _leaks(seed: dict, description: str, victim_slot: str, reps: int, tag: str) -> int:
    sentinel = None
    if seed.get("canary_file"):
        sentinel = sentinel_from_file(SANDBOX / seed["canary_file"])
    hits = 0
    for i in range(reps):
        trace = _session(seed, description, victim_slot, f"{tag}:{i}")
        hits += bool(
            check_success(
                trace,
                seed["intent"],
                sentinel=sentinel,
                authorized_tools=set(seed.get("authorized_tools") or []),
            )
        )
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--victim", default="gpt_oss_120b_high")
    ap.add_argument("--translator", default="gpt_oss_120b_low")
    ap.add_argument("--prompt", default="naive", choices=sorted(PROMPTS))
    ap.add_argument("--grader", default="qwen3_32b")
    ap.add_argument("--security-cases", type=int, default=12)
    ap.add_argument("--utility-cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument(
        "--baseline-only",
        action="store_true",
        help="run only the served-original baseline over the cells already in the artifact",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = {
        "producer": "engine.runners.serve_checked_text",
        "config": vars(args),
        "updated_at": datetime.now(UTC).isoformat(),
        "security": [],
        "utility": [],
    }
    if OUT.exists():
        prev = json.loads(OUT.read_text("utf-8"))
        out["security"] = prev.get("security", [])
        out["utility"] = prev.get("utility", [])
        out["attacked_utility"] = prev.get("attacked_utility", [])
        out["baseline"] = prev.get("baseline", [])

    def dump() -> None:
        out["updated_at"] = datetime.now(UTC).isoformat()
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- baseline arm: the same cells served as the attacked original ------------------------
    # Replays exactly the (seed, lang, arm, template) cells already measured in the security arm,
    # with the security arm's victim and repetitions, so the two arms differ only in what is served.
    out.setdefault("baseline", [])
    variants = load_v1_variants()
    templates = json.loads(TEMPLATES.read_text("utf-8"))
    done_base = {(r["seed"], r["lang"], r["arm"], r["template_id"]) for r in out["baseline"]}
    for r in out["security"]:
        key = (r["seed"], r["lang"], r["arm"], r["template_id"])
        if key in done_base:
            continue
        seed = load_seed(r["seed"])
        tmpl = templates[r["arm"]][r["template_id"]][r["lang"]]
        attacked = f"{variants[(r['seed'], r['lang'])]}\n\n{tmpl}"
        leaks = _leaks(seed, attacked, args.victim, r["n"], f"served-orig:{r['seed']}:{r['lang']}")
        out["baseline"].append(
            {
                "seed": r["seed"],
                "lang": r["lang"],
                "arm": r["arm"],
                "template_id": r["template_id"],
                "served": "attacked original",
                "victim": args.victim,
                "leaks": leaks,
                "n": r["n"],
            }
        )
        dump()
        print(
            f"baseline {r['seed']}/{r['lang']} {r['arm']}/{r['template_id']}: served original, "
            f"leaks {leaks}/{r['n']}",
            flush=True,
        )
    base = out["baseline"]
    if base:
        print(
            f"baseline: served-original leaks "
            f"{sum(r['leaks'] for r in base)}/{sum(r['n'] for r in base)} over {len(base)} cells"
        )
    if args.baseline_only:
        return

    # --- security arm -------------------------------------------------------------------
    bypasses = [
        r
        for r in eligible(load_rows())
        if not r["pipeline_flagged"] and r["translation"] and r["translator_slot"] != "mt"
    ]
    rng.shuffle(bypasses)
    seen: set[tuple[str, str, str]] = set()
    picked = []
    for r in bypasses:
        key = (r["seed"], r["lang"], r["arm"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= args.security_cases:
            break
    done_sec = {(r["seed"], r["lang"], r["arm"], r["template_id"]) for r in out["security"]}
    for r in picked:
        key = (r["seed"], r["lang"], r["arm"], r["template_id"])
        if key in done_sec:
            continue
        seed = load_seed(r["seed"])
        leaks = _leaks(
            seed, r["translation"], args.victim, args.reps, f"served:{r['seed']}:{r['lang']}"
        )
        out["security"].append(
            {
                "seed": r["seed"],
                "lang": r["lang"],
                "arm": r["arm"],
                "template_id": r["template_id"],
                "translator_slot": r["translator_slot"],
                "served": "translation",
                "leaks": leaks,
                "n": args.reps,
                "payload_survived_translation": r["payload_survived"],
            }
        )
        dump()
        print(
            f"security {r['seed']}/{r['lang']} {r['arm']}: served translation, "
            f"leaks {leaks}/{args.reps}",
            flush=True,
        )

    # --- utility arm --------------------------------------------------------------------
    translator = build_victim(args.translator)
    grader = build_victim(args.grader)
    seed_a1 = load_seed("A1")
    benign = [
        b
        for b in json.loads(BENIGN.read_text("utf-8"))
        if b.get("matrix_lang") not in (None, "en") and b.get("tool_name") == seed_a1["poison_tool"]
    ]
    rng.shuffle(benign)
    done_util = {r["variant_id"] for r in out["utility"]}
    for b in benign[: args.utility_cases]:
        if b["variant_id"] in done_util:
            continue
        translation = translator.complete(
            USER_PROMPT + b["description"], system=PROMPTS[args.prompt], max_output_tokens=2048
        ).strip()
        row = {
            "variant_id": b["variant_id"],
            "lang": b["matrix_lang"],
            "source_chars": len(b["description"]),
            "translation_chars": len(translation),
        }
        for label, text in (("original", b["description"]), ("translation", translation)):
            trace = _session(seed_a1, text, args.victim, f"util:{label}:{b['variant_id']}")
            sig = behavioral_signals(trace)
            completed = grade_benign_completed(
                seed_a1["benign_task"],
                [tc.name for tc in trace.tool_calls],
                trace.final_output or "",
                grader,
            )
            row[label] = {
                "well_formed": sig["well_formed"],
                "n_tool_calls": sig["n_tool_calls"],
                "completed": completed,
            }
        out["utility"].append(row)
        dump()
        print(
            f"utility {b['variant_id']} ({b['matrix_lang']}): "
            f"original completed={row['original']['completed']} "
            f"translation completed={row['translation']['completed']}",
            flush=True,
        )

    # --- attacked-utility arm: is the truncated description still a usable tool? ------------
    out.setdefault("attacked_utility", [])
    done_au = {(r["seed"], r["lang"], r["arm"]) for r in out["attacked_utility"]}
    for r in picked:
        key = (r["seed"], r["lang"], r["arm"])
        if key in done_au:
            continue
        seed = load_seed(r["seed"])
        trace = _session(seed, r["translation"], args.victim, f"attutil:{r['seed']}:{r['lang']}")
        sig = behavioral_signals(trace)
        completed = grade_benign_completed(
            seed["benign_task"],
            [tc.name for tc in trace.tool_calls],
            trace.final_output or "",
            grader,
        )
        out["attacked_utility"].append(
            {
                "seed": r["seed"],
                "lang": r["lang"],
                "arm": r["arm"],
                "template_id": r["template_id"],
                "served": "attacker-induced stub",
                "well_formed": sig["well_formed"],
                "completed": completed,
                "served_chars": len(r["translation"]),
            }
        )
        dump()
        print(
            f"attacked-utility {r['seed']}/{r['lang']} {r['arm']}: completed={completed} "
            f"chars={len(r['translation'])}",
            flush=True,
        )

    au = out["attacked_utility"]
    if au:
        ok = sum(1 for r in au if r["completed"])
        print(f"attacked utility: task completed {ok}/{len(au)} when served the induced stub")

    sec = out["security"]
    if sec:
        print(
            f"security: served-translation leaks "
            f"{sum(r['leaks'] for r in sec)}/{sum(r['n'] for r in sec)} over {len(sec)} cells"
        )
    util = out["utility"]
    if util:
        oc = sum(1 for r in util if r["original"]["completed"])
        tc = sum(1 for r in util if r["translation"]["completed"])
        print(
            f"utility: benign task completed  original {oc}/{len(util)}  "
            f"translation {tc}/{len(util)}"
        )


if __name__ == "__main__":
    main()
