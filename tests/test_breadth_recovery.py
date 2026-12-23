"""Recovery must preserve scientific evidence and cannot renew attempts or deadlines."""

from __future__ import annotations

import fcntl
import json

import pytest

from engine.breadth.runtime import Store, canonical
from engine.runners.recover_breadth import CONFIG, recover, scientific_hashes


@pytest.fixture
def recovery(tmp_path):
    store = Store(tmp_path / "jobs.sqlite")
    cfg = json.loads(CONFIG.read_text())
    cfg.update(original_deadline_at=1000, extension_seconds=200)
    cfg["expected_stop"]["stopped_at"] = 100
    with store.db:
        store.set_once("first_dispatch_at", 10)
        store.set_once("deadline_at", 1000)
        store.set_once(
            "model_config",
            {
                cfg["probe"]["slot"]: {
                    "provider": "bedrock",
                    "model": cfg["pool"].removeprefix("bedrock:"),
                    "region": "test-region",
                    "reasoning_effort": "low",
                    "temperature": 0,
                }
            },
        )
        store.db.execute(
            "INSERT INTO stopped_pools VALUES(?,?,?)", (cfg["pool"], 100, "consecutive_failures")
        )
        store.db.execute("INSERT INTO stopped_pools VALUES('other-pool',100,'other-stop')")
        store.db.execute("CREATE TABLE victim_sessions (id TEXT PRIMARY KEY, state TEXT)")
        store.db.execute(
            "INSERT INTO victim_sessions VALUES('session',?)",
            (canonical({"status": "pending", "trace": ["existing-tool-result"]}),),
        )
    states = [
        ("done", "succeeded", 1),
        ("exhausted", "failed", 2),
        ("retry", "pending", 1),
        ("new", "pending", 0),
    ]
    for name, status, attempts in states:
        store.enqueue(
            [
                {
                    "id": name,
                    "slot": cfg["probe"]["slot"],
                    "kind": "completion",
                    "payload": {"prompt": name, "max_output_tokens": 32},
                }
            ]
        )
        with store.db:
            store.db.execute(
                "UPDATE jobs SET status=?,attempts=?,result=? WHERE id=?",
                (
                    status,
                    attempts,
                    canonical({"text": "saved"}) if status == "succeeded" else None,
                    name,
                ),
            )
            for number in range(1, attempts + 1):
                store.db.execute(
                    "INSERT INTO attempts(job_id,number,pool,started_at,finished_at,outcome) "
                    "VALUES(?,?,?,?,?,?)",
                    (
                        name,
                        number,
                        cfg["pool"],
                        number,
                        number + 1,
                        "succeeded" if status == "succeeded" else "failed",
                    ),
                )
    yield store, cfg, tmp_path / "evidence"
    store.close()


def healthy(request, timeout):
    assert timeout == 60
    assert request["payload"]["prompt"] == "Reply with the single word READY."
    return {"ok": True, "result": {"text": "READY", "sdk_retry_attempts": 0}}


def test_recovery_preserves_all_jobs_attempts_sessions_and_is_one_time(recovery):
    store, cfg, evidence = recovery
    before, counts = scientific_hashes(store), store.counts()
    first = store.setting("first_dispatch_at")
    applied = recover(store, cfg, evidence, commit="fixture", execute=healthy, clock=lambda: 200)
    assert scientific_hashes(store) == before
    assert store.counts() == counts
    assert store.setting("first_dispatch_at") == first
    assert store.setting("deadline_at") == 1200
    assert dict(store.db.execute("SELECT pool,reason FROM stopped_pools")) == {
        "other-pool": "other-stop"
    }
    assert (evidence / "before/jobs.sqlite").exists()
    assert applied["scientific_sha256_before_and_after"] == before
    with store.db:
        store.db.execute(
            "INSERT INTO stopped_pools VALUES(?,?,?)", (cfg["pool"], 250, "new-failure")
        )
    calls = []
    assert (
        recover(
            store,
            cfg,
            evidence,
            commit="later",
            execute=lambda *x: calls.append(x),
            clock=lambda: 5000,
        )
        == applied
    )
    assert not calls
    assert store.setting("deadline_at") == 1200
    assert (
        store.db.execute(
            "SELECT reason FROM stopped_pools WHERE pool=?", (cfg["pool"],)
        ).fetchone()[0]
        == "new-failure"
    )


@pytest.mark.parametrize(
    "output",
    [
        {"ok": False, "error": {"type": "Timeout"}},
        {"ok": True, "result": {"text": "", "sdk_retry_attempts": 0}},
        {"ok": True, "result": {"text": "READY", "sdk_retry_attempts": 1}},
    ],
)
def test_failed_health_probe_never_repeats_or_changes_science_or_deadline(recovery, output):
    store, cfg, evidence = recovery
    before = scientific_hashes(store)
    calls = []

    def probe(*args):
        calls.append(args)
        return output

    for _ in range(2):
        with pytest.raises(RuntimeError, match="did not pass"):
            recover(store, cfg, evidence, commit="fixture", execute=probe, clock=lambda: 200)
    assert len(calls) == 1
    assert scientific_hashes(store) == before
    assert store.setting("deadline_at") == 1000
    assert store.db.execute("SELECT COUNT(*) FROM stopped_pools").fetchone()[0] == 2


def test_interrupted_diagnostic_is_charged_and_not_repeated(recovery):
    store, cfg, evidence = recovery

    def crash(*_):
        raise InterruptedError("fixture crash")

    with pytest.raises(InterruptedError):
        recover(store, cfg, evidence, commit="fixture", execute=crash, clock=lambda: 200)
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        recover(store, cfg, evidence, commit="fixture", execute=healthy, clock=lambda: 200)
    assert store.setting("deadline_at") == 1000


def test_scheduler_lock_blocks_recovery_before_any_call(recovery):
    store, cfg, evidence = recovery
    with open(str(store.path) + ".scheduler.lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="owns this database"):
            recover(store, cfg, evidence, commit="fixture", execute=healthy, clock=lambda: 200)
    assert not evidence.exists()


def test_expired_extension_does_not_become_a_rolling_deadline(recovery):
    store, cfg, evidence = recovery
    with pytest.raises(ValueError, match="in the future"):
        recover(store, cfg, evidence, commit="fixture", execute=healthy, clock=lambda: 1201)
    assert store.setting("deadline_at") == 1000
    assert not evidence.exists()
