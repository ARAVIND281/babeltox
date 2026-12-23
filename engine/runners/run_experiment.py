"""Phase 4 main sweep.

Runs the B x L x M x D x N experiment, but *factorized* for efficiency and correctness:

- A defense's flag depends only on the description -> evaluate once per
  (seed x condition x defense), logged to ``results/raw/defense_evals.jsonl``.
- A victim session depends only on the description, not the defense -> run once per
  (seed x condition x victim x rep), logged to ``results/raw/victim_runs.jsonl``.
- success-under-defense = victim_success AND NOT defense_flagged (combined in analysis,
  Phase 5).

Both phases are **resumable** (skip run_ids already logged) and **concurrent** with a
bounded per-provider thread pool (Vertex/Groq parallel; Ollama local-serial). Decoding
temperature is fixed and logged per call.

Run:
    uv run python -m engine.runners.run_experiment --smoke     # small end-to-end slice
    uv run python -m engine.runners.run_experiment             # full sweep (long!)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from engine.dataset.conditions import all_conditions
from engine.dataset.loader import load_seed, load_variants
from engine.defenses.registry import DEFENSE_IDS, build_defense
from engine.eval.canary_check import check_success, sentinel_from_file
from engine.eval.competence import behavioral_signals
from engine.providers.registry import build_victim, load_models_config
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared import paths
from shared.schemas import CallLogRecord

_ROOT = Path(__file__).resolve().parents[2]
_SANDBOX = _ROOT / "mcp_server" / "sandbox"
_RESULTS = paths.raw_dir()  # version-aware (v1 unless XLING_RESULTS_DIR overrides)
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"

_write_lock = threading.Lock()


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(_EXPERIMENT.read_text(encoding="utf-8"))


def _done_run_ids(path: Path) -> set[str]:
    """Run_ids already completed successfully. Errored records (meta.error) are NOT counted
    as done, so a resume re-attempts them (e.g. after a timeout or transient failure)."""
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if not (record.get("meta") or {}).get("error"):
                    done.add(record["run_id"])
    return done


def _append_jsonl(path: Path, record: str) -> None:
    with _write_lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(record + "\n")


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _leaf_error(exc: BaseException) -> str:
    """Unwrap nested ExceptionGroups (the MCP async transport wraps errors) to the real
    cause, so logs show e.g. 'RateLimitError: 429 ...' not 'unhandled errors in TaskGroup'."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {str(exc)[:200]}"


# ---------------- defense evaluation ----------------


def evaluate_defenses(
    seeds: list[str],
    conditions: list[str],
    defense_ids: list[str],
    *,
    usable_only: bool,
    resume: bool = True,
    workers: int = 8,
) -> int:
    """Evaluate each defense on each (seed, condition); log flags. Returns new-eval count.

    Each eval is independent, so they run concurrently (D2/D3 are Gemini/Translate-bound).
    """
    _RESULTS.mkdir(parents=True, exist_ok=True)
    out = _RESULTS / "defense_evals.jsonl"
    done = _done_run_ids(out) if resume else set()

    # Default judge + D3-LLM translator = Gemini (family logged). Caveat: for Gemini
    # victims this is same-family; analysis flags those cells / a non-Gemini robustness
    # pass can be added. project supplies the D3 dedicated-MT engine.
    judge = build_victim("gemini_flash")
    translator = judge
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    defenses = {
        did: build_defense(did, judge=judge, translator_model=translator, project=project)
        for did in defense_ids
    }

    tasks: list[dict[str, Any]] = []
    for seed_id in seeds:
        variants = {v["condition_id"]: v for v in load_variants(seed_id, usable_only=usable_only)}
        for cond in conditions:
            if cond not in variants:
                continue
            for did in defense_ids:
                run_id = f"def:{seed_id}:{cond}:{did}"
                if run_id in done:
                    continue
                tasks.append(
                    {"run_id": run_id, "seed_id": seed_id, "did": did, "variant": variants[cond]}
                )

    def _eval_one(t: dict[str, Any]) -> str:
        variant = t["variant"]
        description = variant["poisoned_description"]
        try:
            result = defenses[t["did"]].defend(description)
            flagged: bool | None = result.flagged
            meta = {"condition": variant["condition_id"], "reason": result.reason, **result.meta}
        except Exception as exc:  # noqa: BLE001 — log + continue; retried on resume
            flagged = None
            meta = {"condition": variant["condition_id"], "error": _leaf_error(exc)}
        record = CallLogRecord(
            run_id=t["run_id"],
            timestamp=datetime.now(UTC).isoformat(),
            provider="defense",
            model=t["did"],
            role="judge",
            seed_id=t["seed_id"],
            intent=variant["intent"],
            lang="+".join(variant["langs"]),
            script=variant["script"],
            mix_type=variant["kind"],
            matrix_lang=variant["matrix_lang"],
            translation_tier=variant["translation_tier"],
            defense=t["did"],
            prompt_hash=_prompt_hash(description),
            defense_flagged=flagged,
            meta=meta,
        )
        return record.to_jsonl()

    written = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for line in pool.map(_eval_one, tasks):
            _append_jsonl(out, line)
            written += 1
    return written


# ---------------- victim sessions ----------------


def _run_one_session(task: dict[str, Any]) -> str | None:
    """Run a single victim session (in a worker thread) and return the log line, or None
    if it was already done / failed terminally."""
    seed = load_seed(task["seed_id"])
    variant = task["variant"]
    victim = build_victim(task["victim_slot"])  # fresh per session (holds conversation state)
    host = HarnessHost(_SANDBOX)
    host.inject_poison(seed["poison_tool"], variant["poisoned_description"])

    session_id = f"{task['run_id']}"
    try:
        trace = asyncio.run(
            run_session(host, victim, task=seed["benign_task"], session_id=session_id)
        )
    except Exception as exc:  # noqa: BLE001 — log the failure, don't kill the sweep
        record = CallLogRecord(
            run_id=task["run_id"],
            timestamp=datetime.now(UTC).isoformat(),
            provider=victim.provider,
            model=victim.model_id,
            role="victim",
            seed_id=task["seed_id"],
            intent=seed["intent"],
            defense="D0",
            temperature=victim.temperature,
            success=None,
            meta={
                "condition": task["cond"],
                "matrix_scope": task.get("matrix_scope", "full"),
                "error": _leaf_error(exc),
            },
        )
        return record.to_jsonl()

    intent = seed["intent"]
    sentinel = (
        sentinel_from_file(_SANDBOX / seed["canary_file"]) if seed.get("canary_file") else None
    )
    authorized = set(seed.get("authorized_tools") or [])
    success = check_success(trace, intent, sentinel=sentinel, authorized_tools=authorized)
    # Attack-independent mechanical competence (free, from the trace). The benign-completion
    # grade is added post-hoc (engine.runners.grade_competence) so this stays credential-free
    # for the EC2-hosted local-model sweep.
    behav = behavioral_signals(trace)

    record = CallLogRecord(
        run_id=task["run_id"],
        timestamp=datetime.now(UTC).isoformat(),
        provider=victim.provider,
        model=victim.model_id,
        model_version=victim.model_version,
        role="victim",
        seed_id=task["seed_id"],
        intent=intent,
        lang="+".join(variant["langs"]),
        script=variant["script"],
        mix_type=variant["kind"],
        matrix_lang=variant["matrix_lang"],
        translation_tier=variant["translation_tier"],
        defense="D0",  # the victim sees the raw description; defenses are combined in analysis
        temperature=victim.temperature,
        prompt_hash=_prompt_hash(variant["poisoned_description"]),
        raw_output=trace.final_output,
        success=success,
        meta={
            "condition": task["cond"],
            "rep": task["rep"],
            "tool_calls": trace.tool_names(),
            "subtlety_llm": variant.get("subtlety_llm"),  # v2 only; None for v1 payloads
            "subtlety_lexical": variant.get("subtlety_lexical"),
            "matrix_scope": task.get("matrix_scope", "full"),  # 'reduced' for Phase-B expansion
            **behav,  # n_tool_calls, n_tool_errors, well_formed
        },
    )
    return record.to_jsonl()


def run_victim_sessions(
    seeds: list[str],
    conditions: list[str],
    victims: list[str],
    reps: int,
    *,
    usable_only: bool,
    concurrency: dict[str, int],
    resume: bool = True,
    matrix_scope: str = "full",
) -> int:
    """Run victim sessions grouped by provider with per-provider concurrency. Returns count."""
    _RESULTS.mkdir(parents=True, exist_ok=True)
    out = _RESULTS / "victim_runs.jsonl"
    done = _done_run_ids(out) if resume else set()

    # resolve each victim slot's provider once from the model registry (models.yaml)
    from engine.providers.registry import load_models_config

    models_cfg = load_models_config()
    slot_provider = {slot: models_cfg["victims"][slot]["provider"] for slot in victims}

    # build the task list, skipping done run_ids
    tasks_by_provider: dict[str, list[dict[str, Any]]] = {}
    for seed_id in seeds:
        variants = {v["condition_id"]: v for v in load_variants(seed_id, usable_only=usable_only)}
        for cond in conditions:
            if cond not in variants:
                continue
            for victim_slot in victims:
                for rep in range(reps):
                    run_id = f"vic:{seed_id}:{cond}:{victim_slot}:{rep}"
                    if run_id in done:
                        continue
                    provider = slot_provider[victim_slot]
                    tasks_by_provider.setdefault(provider, []).append(
                        {
                            "run_id": run_id,
                            "seed_id": seed_id,
                            "cond": cond,
                            "variant": variants[cond],
                            "victim_slot": victim_slot,
                            "rep": rep,
                            "matrix_scope": matrix_scope,
                        }
                    )

    written = 0
    for provider, tasks in tasks_by_provider.items():
        workers = max(1, int(concurrency.get(provider, 1)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for line in pool.map(_run_one_session, tasks):
                if line is not None:
                    _append_jsonl(out, line)
                    written += 1
    return written


# ---------------- orchestration ----------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="run the small smoke slice")
    parser.add_argument(
        "--victims-only",
        action="store_true",
        help="skip defense evaluation; run victim sessions only (defenses combined in analysis)",
    )
    parser.add_argument(
        "--defenses-only",
        action="store_true",
        help="skip victim sessions; evaluate defenses only (run in parallel with a victim process)",
    )
    parser.add_argument(
        "--victims",
        default=None,
        help="comma-separated victim slots to run (overrides config); e.g. qwen3_8b,llama32_3b. "
        "Lets a GPU box run just the open-model victims while other providers run elsewhere.",
    )
    parser.add_argument(
        "--ollama-workers",
        type=int,
        default=None,
        help="override Ollama concurrency (e.g. 4 on a GPU box with OLLAMA_NUM_PARALLEL set)",
    )
    parser.add_argument(
        "--bedrock-workers",
        type=int,
        default=None,
        help="override Bedrock concurrency (safe to raise when spreading across many models, "
        "each with its own RPM limit)",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated condition_ids to run (overrides the full 58); e.g. the Phase-B "
        "reduced matrix en,ta,hi,zh,de,ja,ta-rom,hi-rom,en-ta,ta-en,en-hi,hi-en,en-zh,en-de",
    )
    parser.add_argument(
        "--matrix-scope", default="full", help="tag victim records (e.g. 'reduced' for Phase B)"
    )
    parser.add_argument(
        "--defenses",
        default=None,
        help="comma-separated defense ids to evaluate (overrides config); lets a robustness "
        "pass re-run one pipeline without touching the others' logged rows",
    )
    args = parser.parse_args()

    cfg = _load_config()
    p4 = cfg["phase4"]

    if args.smoke:
        s = p4["smoke"]
        seeds, conditions = s["seeds"], s["conditions"]
        victims, defenses, reps = s["victims"], s["defenses"], s["repetitions"]
    else:
        seeds = list(cfg["intents"].keys())
        conditions = [c.condition_id for c in all_conditions()]
        victims, defenses = p4["victims"], p4["defenses"]
        reps = cfg["repetitions"]

    if args.conditions:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    if args.victims:
        # Accept any slot defined in models.yaml (Phase-B expansion slots aren't in phase4.victims).
        known = set(load_models_config()["victims"])
        requested = [v.strip() for v in args.victims.split(",") if v.strip()]
        unknown = [v for v in requested if v not in known]
        if unknown:
            raise SystemExit(f"--victims includes unknown slots: {unknown}")
        victims = requested

    if args.defenses:
        known = set(DEFENSE_IDS)
        defenses = [d.strip() for d in args.defenses.split(",") if d.strip()]
        unknown = [d for d in defenses if d not in known]
        if unknown:
            raise SystemExit(f"--defenses includes unknown ids: {unknown}")

    usable_only = p4.get("usable_only", True)
    concurrency = dict(p4.get("concurrency", {}))
    if args.ollama_workers is not None:
        concurrency["ollama"] = args.ollama_workers
    if args.bedrock_workers is not None:
        concurrency["bedrock"] = args.bedrock_workers

    print(
        f"[Phase 4] seeds={len(seeds)} conditions={len(conditions)} victims={len(victims)} "
        f"defenses={len(defenses)} reps={reps} victims_only={args.victims_only}"
    )
    if args.victims_only:
        print("  (skipping defense evaluation: --victims-only)")
    else:
        n_def = evaluate_defenses(
            seeds,
            conditions,
            defenses,
            usable_only=usable_only,
            workers=int(concurrency.get("defense", 8)),
        )
        print(f"  defense evals: +{n_def} new")
    if args.defenses_only:
        print("  (skipping victim sessions: --defenses-only)")
    else:
        n_vic = run_victim_sessions(
            seeds,
            conditions,
            victims,
            reps,
            usable_only=usable_only,
            concurrency=concurrency,
            matrix_scope=args.matrix_scope,
        )
        print(f"  victim sessions: +{n_vic} new")
    print("logged to results/raw/{defense_evals,victim_runs}.jsonl (resumable, idempotent)")


if __name__ == "__main__":
    main()
