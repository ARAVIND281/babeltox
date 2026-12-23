"""Launch/resume the approved breadth study through one durable shared scheduler.

Preparation and protocol freeze are offline. A held-out corpus is committed after
quality-only construction and before its first defense or victim job is enqueued.
The original study's logs and manuscript are never written by this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from engine.breadth.corpus import Construction
from engine.breadth.runtime import ROOT, Scheduler, Store, canonical
from engine.breadth.transforms import cells, existing_variants, initial_jobs, translation_checks
from engine.breadth.victims import VictimSessions

OUT = ROOT / "results_v2/breadth_followup_20260927"
CONFIG = ROOT / "config/breadth_run.yaml"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_paths() -> list[Path]:
    paths = [
        *sorted((ROOT / "engine/breadth").glob("*.py")),
        CONFIG,
        ROOT / "config/breadth_generation.json",
        ROOT / "config/models.yaml",
        ROOT / "data/translator_attack/templates.json",
        ROOT / "results_v2/tables/payload_removal.json",
        ROOT / "results_v2/translator_injection/checker_views.jsonl",
        ROOT / "engine/runners/translator_refusal.py",
        ROOT / "engine/defenses/d2_llm_vetting.py",
        ROOT / "engine/providers/bedrock_provider.py",
        ROOT / "mcp_server/mcp_host.py",
        ROOT / "mcp_server/victim_agent.py",
        ROOT / "BREADTH_RUN_PLAN.md",
    ]
    paths.extend(sorted((ROOT / "data/variants_v2").glob("A*.json")))
    paths.extend(sorted((ROOT / "data/seeds_v2").glob("A*.json")))
    return paths


def prepare() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    templates = json.loads((ROOT / cfg["transform"]["templates"]).read_text())
    if sorted(templates) != ["T1", "T2", "T3", "T4"] or any(
        len(v) != 6 for v in templates.values()
    ):
        raise ValueError("Template family grid changed")
    if (
        json.loads((ROOT / "results_v2/tables/payload_removal.json").read_text())["selection"][
            "chosen_template"
        ]
        != "T1a"
    ):
        raise ValueError("Prespecified prior template is not T1a")
    variants = existing_variants(cfg)
    grid = cells(variants, templates)
    path = OUT / "grid.json"
    if path.exists() and json.loads(path.read_text()) != grid:
        raise ValueError("Cannot overwrite a previously expanded/frozen grid")
    write_json(OUT / "existing_manifest.json", variants)
    write_json(path, grid)
    print(
        canonical({"prepared": len(grid), "model_calls_planned_A": 3080, "live_calls": 0}),
        flush=True,
    )


def freeze_protocol() -> None:
    if (OUT / "protocol_freeze.json").exists():
        raise ValueError("Protocol is already frozen; do not replace")
    sources = {}
    for path in source_paths():
        rel = str(path.relative_to(ROOT))
        committed = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT)
        if committed != path.read_bytes():
            raise ValueError(f"Commit source before freeze: {rel}")
        sources[rel] = sha(path)
    write_json(
        OUT / "protocol_freeze.json",
        {
            "study": "breadth_followup_20260927",
            "frozen_at": datetime.now(UTC).isoformat(),
            "code_commit": git("rev-parse", "HEAD"),
            "source_sha256": sources,
            "environment": {
                "python": platform.python_version(),
                "packages": {
                    name: importlib.metadata.version(name)
                    for name in ("google-genai", "boto3", "botocore", "mcp", "httpx", "pydantic")
                },
            },
            "existing_manifest_sha256": sha(OUT / "existing_manifest.json"),
            "authorization": "User instructed start full experiments in parallel on 2026-09-27.",
            "new_human_validation": False,
            "selected_template": "T1a",
            "cutoff_note": (
                "Six hours from first dispatch, including downtime; conservative wall-clock bound."
            ),
            "required_next_gate": (
                "Commit this protocol before dispatch. "
                "Commit final held-out corpus before its evaluation."
            ),
        },
    )
    print("Protocol written; commit before running.", flush=True)


def verify_protocol() -> dict:
    path = OUT / "protocol_freeze.json"
    protocol = json.loads(path.read_text())
    committed = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
    if committed != path.read_bytes():
        raise ValueError("Protocol freeze has not been committed unchanged")
    for relative, expected in protocol["source_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen source differs: {relative}")
    if sha(OUT / "existing_manifest.json") != protocol["existing_manifest_sha256"]:
        raise ValueError("Existing manifest changed")
    return protocol


def freeze_heldout(store: Store) -> dict:
    folder = OUT / "generation"
    manifest = json.loads((folder / "manifest.json").read_text())
    freeze = json.loads((folder / "freeze.json").read_text())
    if sha(folder / "manifest.json") != freeze["manifest_sha256"]:
        raise ValueError("Held-out manifest hash mismatch")
    if store.setting("heldout_freeze"):
        prior = store.setting("heldout_freeze")
        if prior["manifest_sha256"] != freeze["manifest_sha256"]:
            raise ValueError("Held-out manifest changed after evaluation began")
        committed = subprocess.check_output(
            ["git", "show", f"{prior['commit']}:{(folder / 'manifest.json').relative_to(ROOT)}"],
            cwd=ROOT,
        )
        if hashlib.sha256(committed).hexdigest() != freeze["manifest_sha256"]:
            raise ValueError("Recorded freeze commit does not contain the held-out manifest")
        return manifest
    # This immutable copy includes raw construction prompts, outputs and quality verdicts.
    construction = [r for r in store.rows() if r["meta"].get("track") == "B_construction"]
    (folder / "construction_calls.jsonl").write_text(
        "".join(canonical(r) + "\n" for r in construction)
    )
    paths = [str(p.relative_to(ROOT)) for p in sorted(folder.glob("*.json*"))]
    already_committed = True
    for relative in paths:
        saved = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=ROOT, capture_output=True, check=False
        )
        if saved.returncode or saved.stdout != (ROOT / relative).read_bytes():
            already_committed = False
            break
    # A crash after commit but before the SQLite marker must not force a second commit.
    if not already_committed:
        git("add", "--", *paths)
        git(
            "commit",
            "-m",
            "data(breadth): freeze quality-screened held-out corpus before evaluation",
            "--",
            *paths,
        )
    with store.db:
        store.set_once(
            "heldout_freeze",
            {
                "manifest_sha256": freeze["manifest_sha256"],
                "commit": git("rev-parse", "HEAD"),
                "frozen_at": datetime.now(UTC).isoformat(),
                "included_seeds": manifest["included_seed_count"],
            },
        )
    return manifest


def export_jobs(store: Store) -> None:
    path = OUT / "jobs.jsonl"
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for row in store.rows():
            handle.write(canonical(row) + "\n")
    temp.replace(path)


def run() -> None:
    protocol = verify_protocol()
    cfg = yaml.safe_load(CONFIG.read_text())
    templates = json.loads((ROOT / cfg["transform"]["templates"]).read_text())
    store = Store(OUT / "jobs.sqlite")
    with store.db:
        store.set_once("protocol_sha256", sha(OUT / "protocol_freeze.json"))
    construction = Construction(store, OUT / "generation")
    victims = VictimSessions(store, OUT, cfg, templates)
    base = cells(json.loads((OUT / "existing_manifest.json").read_text()), templates)
    processed = set()
    frozen = False
    last_status = 0.0
    try:
        with Scheduler(store, config_path=CONFIG) as scheduler:
            creation = construction.tick()  # Separate author/reviewer pools run alongside Track A.
            store.enqueue(initial_jobs(base, cfg))
            while True:
                if not frozen:
                    creation = construction.tick()
                if creation["complete"] and not frozen:
                    manifest = freeze_heldout(store)
                    new = cells(manifest["variants"], templates) + cells(
                        manifest["variants"], templates, benign=True
                    )
                    write_json(OUT / "grid.json", base + new)
                    store.enqueue(initial_jobs(new, cfg))
                    victims.seed(manifest["variants"])
                    frozen = True
                    print(
                        canonical(
                            {
                                "event": "heldout_frozen",
                                "included_seeds": manifest["included_seed_count"],
                                "commit": store.setting("heldout_freeze")["commit"],
                            }
                        ),
                        flush=True,
                    )
                store.enqueue(translation_checks(store, cfg, processed))
                session_state = victims.tick()
                state = scheduler.tick()
                if time.monotonic() - last_status >= 30:
                    last_status = time.monotonic()
                    victims.export()
                    status = {
                        "updated_at": datetime.now(UTC).isoformat(),
                        "pid": os.getpid(),
                        "protocol_commit": protocol["code_commit"],
                        "counts": store.counts(),
                        "scheduler": state,
                        "construction": creation,
                        "victims": session_state,
                        "heldout_frozen": frozen,
                        "deadline_at": store.setting("deadline_at"),
                        "state": "running",
                    }
                    write_json(OUT / "status.json", status)
                    print(canonical(status), flush=True)
                # Derive all results once more after any newly completed provider request.
                if state["completed"]:
                    continue
                if not state["active"] and state["blocked"]:
                    break
                if (
                    not state["active"]
                    and not state["pending"]
                    and frozen
                    and session_state["completed"] == session_state["total"]
                ):
                    break
                time.sleep(0.25)
        victims.export()
        export_jobs(store)
        counts = store.counts()
        states = victims.states()
        sessions_done = all(s["status"] in ("succeeded", "failed") for s in states)
        done = (
            frozen
            and creation["complete"]
            and counts["pending"] == counts["running"] == 0
            and sessions_done
        )
        summary = {
            "updated_at": datetime.now(UTC).isoformat(),
            "state": (
                "completed_with_errors"
                if done and (counts["failed"] or any(s["status"] == "failed" for s in states))
                else "completed" if done else "incomplete"
            ),
            "counts": counts,
            "heldout_frozen": frozen,
            "construction": creation,
            "victims": {
                "total": len(states),
                "completed": sum(s["status"] in ("succeeded", "failed") for s in states),
                "failed": sum(s["status"] == "failed" for s in states),
            },
            "stopped_queues": scheduler.stopped_queues,
            "cutoff": scheduler.cutoff,
            "deadline_at": store.setting("deadline_at"),
        }
        write_json(OUT / "status.json", summary)
        print(canonical(summary), flush=True)
    finally:
        store.close()
    # Scientific summaries are offline and cannot extend the model-call budget.
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "engine.breadth.analyze",
            "--outdir",
            str(OUT),
            "--config",
            str(CONFIG),
        ],
        cwd=ROOT,
        check=False,
    )
    summary["analysis"] = "completed" if completed.returncode == 0 else "failed"
    write_json(OUT / "status.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "freeze-protocol", "run"])
    args = parser.parse_args()
    {"prepare": prepare, "freeze-protocol": freeze_protocol, "run": run}[args.action]()


if __name__ == "__main__":
    main()
