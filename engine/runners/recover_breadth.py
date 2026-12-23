"""Apply the separately committed GPT-OSS recovery amendment once, under the study lock.

This helper does not edit frozen scientific sources or dispatch scientific jobs.
Resume the original coordinator after successful application.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

from engine.breadth.run import OUT, git, sha, verify_protocol, write_json
from engine.breadth.runtime import ROOT, Store, canonical, digest, run_subprocess

CONFIG = ROOT / "config/breadth_recovery_20260928.json"
EVIDENCE = OUT / "recovery_20260928"


def scientific_hashes(store: Store) -> dict[str, str]:
    """Hash exact stored rows, including completed outputs and charged attempts."""
    hashes = {}
    for table, order in (("jobs", "seq"), ("attempts", "job_id,number"), ("victim_sessions", "id")):
        hashed = hashlib.sha256()
        for row in store.db.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            hashed.update((canonical(dict(row)) + "\n").encode())
        hashes[table] = hashed.hexdigest()
    return hashes


def recover(
    store: Store,
    config: dict,
    evidence: Path,
    *,
    commit: str,
    execute=run_subprocess,
    clock=time.time,
) -> dict:
    marker = f"recovery:{config['id']}"
    with open(str(store.path) + ".scheduler.lock", "a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A scheduler owns this database; no recovery was applied") from None
        applied = store.setting(marker)
        if applied is not None:
            if applied["config_sha256"] != digest(config):
                raise ValueError("Applied amendment configuration has changed")
            write_json(evidence / "applied.json", applied)
            return applied  # Never reset a subsequent stop or grant another extension.
        if (
            store.counts()["running"]
            or store.db.execute("SELECT COUNT(*) FROM attempts WHERE outcome='running'").fetchone()[
                0
            ]
        ):
            raise RuntimeError("Running requests must be settled before recovery")
        old_deadline = store.setting("deadline_at")
        if old_deadline != config["original_deadline_at"]:
            raise ValueError("Deadline differs from the authorized amendment")
        stopped = store.db.execute(
            "SELECT * FROM stopped_pools WHERE pool=?", (config["pool"],)
        ).fetchone()
        if stopped is None or dict(stopped) != {"pool": config["pool"], **config["expected_stop"]}:
            raise ValueError("Pool stop differs from the authorized amendment")
        new_deadline = old_deadline + config["extension_seconds"]
        if config["extension_seconds"] <= 0 or clock() >= new_deadline:
            raise ValueError("The fixed amended deadline must be in the future")
        probe = config["probe"]
        if probe["max_attempts"] != 1 or not 0 < probe["timeout_seconds"] <= 60:
            raise ValueError("Recovery allows one bounded diagnostic attempt")
        model = store.setting("model_config")[probe["slot"]]
        if model["provider"] != "bedrock" or f"bedrock:{model['model']}" != config["pool"]:
            raise ValueError("Health request must address the stopped model pool")
        before = scientific_hashes(store)
        probe_marker = marker + ":probe"
        health = store.setting(probe_marker)
        if health is None:
            backup_dir = evidence / "before"
            backup_dir.mkdir(parents=True, exist_ok=False)
            with closing(sqlite3.connect(backup_dir / "jobs.sqlite")) as backup:
                store.db.backup(backup)
            for name in (
                "status.json",
                "analysis.json",
                "analysis.md",
                "bridge_comparison.json",
                "bridge_comparison.md",
                "victims.jsonl",
            ):
                source = store.path.parent / name
                if source.exists():
                    shutil.copy2(source, backup_dir / name)
            write_json(
                evidence / "before_manifest.json",
                {
                    "saved_at": clock(),
                    "counts": store.counts(),
                    "scientific_sha256": before,
                    "files_sha256": {p.name: sha(p) for p in sorted(backup_dir.iterdir())},
                    "stopped_pool": dict(stopped),
                    "original_deadline_at": old_deadline,
                    "first_dispatch_at": store.setting("first_dispatch_at"),
                    "amendment_commit": commit,
                    "config_sha256": digest(config),
                },
            )
            start = clock()
            request = {
                "kind": "completion",
                "payload": probe["payload"],
                "model_config": model,
                "timeout_seconds": probe["timeout_seconds"],
                "deadline_at": start + probe["timeout_seconds"],
            }
            health = {
                "state": "claimed",
                "started_at": start,
                "request": request,
                "amendment_commit": commit,
                "config_sha256": digest(config),
            }
            with store.db:
                store.set_once(probe_marker, health)
                store.event(start, None, "recovery_health_claimed", health)
            output = execute(request, probe["timeout_seconds"])
            health = {**health, "state": "finished", "finished_at": clock(), "output": output}
            with store.db:
                store.db.execute(
                    "UPDATE settings SET value=? WHERE key=?", (canonical(health), probe_marker)
                )
                store.event(clock(), None, "recovery_health_finished", health)
        write_json(evidence / "health.json", health)
        if health["config_sha256"] != digest(config):
            raise ValueError("Diagnostic belongs to a different amendment configuration")
        if health["state"] != "finished":
            raise RuntimeError("Diagnostic outcome is unknown; its one attempt cannot be repeated")
        output = health["output"]
        if (
            not output.get("ok")
            or not output.get("result", {}).get("text", "").strip()
            or output["result"].get("sdk_retry_attempts") != 0
        ):
            raise RuntimeError("Health request did not pass; stop and deadline remain unchanged")
        if clock() >= new_deadline:
            raise RuntimeError("The fixed amended deadline expired during recovery")
        if scientific_hashes(store) != before:
            raise RuntimeError("Scientific state changed while recovery held the scheduler lock")
        applied = {
            "id": config["id"],
            "applied_at": clock(),
            "amendment_commit": commit,
            "config_sha256": digest(config),
            "health_sha256": digest(health),
            "original_deadline_at": old_deadline,
            "deadline_at": new_deadline,
            "first_dispatch_at": store.setting("first_dispatch_at"),
            "cleared_stop": dict(stopped),
            "counts": store.counts(),
            "scientific_sha256_before_and_after": before,
            "study_attempts_reset": 0,
            "additional_operational_attempts": 1,
        }
        with store.db:
            store.db.execute(
                "UPDATE settings SET value=? WHERE key='deadline_at'", (canonical(new_deadline),)
            )
            store.db.execute("DELETE FROM stopped_pools WHERE pool=?", (config["pool"],))
            store.set_once(marker, applied)
            store.event(applied["applied_at"], None, "recovery_amendment_applied", applied)
        write_json(evidence / "applied.json", applied)
        return applied


def main() -> None:
    verify_protocol()
    for path in (
        CONFIG,
        Path(__file__).resolve(),
        ROOT / "BREADTH_RECOVERY_20260928.md",
        ROOT / "tests/test_breadth_recovery.py",
    ):
        # Exact bytes, avoiding newline normalization or stripped whitespace.
        committed = subprocess.check_output(
            ["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT
        )
        if committed != path.read_bytes():
            raise ValueError(f"Commit the recovery amendment before inference: {path.name}")
    store = Store(OUT / "jobs.sqlite")
    try:
        applied = recover(
            store, json.loads(CONFIG.read_text()), EVIDENCE, commit=git("rev-parse", "HEAD")
        )
        print(canonical(applied), flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
