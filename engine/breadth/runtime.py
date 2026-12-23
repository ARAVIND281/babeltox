"""Durable, bounded, shared model scheduler for the breadth follow-up only.

Coordinator contract: enqueue immutable jobs in Store, then repeatedly call
Scheduler.tick() while deriving dependent jobs from successful results. A scheduler
holds an OS lock for the database; all provider attempts share its model-level pools.
SQLite is authoritative. ``calls.jsonl`` is an append-only projection of durable events.
No failed/interrupted attempt is erased and a successfully saved job never repeats.

The six-hour deadline is measured from the first dispatch and persists across restarts.
Downtime counts conservatively, preventing restart from extending the live-compute cap.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    text = value if isinstance(value, str) else canonical(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Store:
    """Single coordinator connection; read-only SQLite inspection may run elsewhere."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT UNIQUE NOT NULL, slot TEXT NOT NULL, kind TEXT NOT NULL,
                payload TEXT NOT NULL, meta TEXT NOT NULL, immutable_hash TEXT NOT NULL,
                prompt_hash TEXT NOT NULL, system_hash TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                result TEXT, last_error TEXT
            );
            CREATE TABLE IF NOT EXISTS attempts (
                job_id TEXT NOT NULL, number INTEGER NOT NULL, pool TEXT NOT NULL,
                started_at REAL NOT NULL, finished_at REAL, outcome TEXT NOT NULL,
                elapsed_seconds REAL, error TEXT, result TEXT,
                PRIMARY KEY(job_id, number)
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL, job_id TEXT, action TEXT NOT NULL, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS stopped_pools (
                pool TEXT PRIMARY KEY, stopped_at REAL NOT NULL, reason TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, seq);
            CREATE INDEX IF NOT EXISTS attempts_pool ON attempts(pool, started_at);
            """)

    def enqueue(self, jobs: list[dict[str, Any]]) -> int:
        added = 0
        with self.db:
            for job in jobs:
                if not isinstance(job.get("id"), str) or not job["id"]:
                    raise ValueError("job requires nonempty string id")
                if job.get("kind") not in {"completion", "chat"}:
                    raise ValueError("job kind must be completion or chat")
                if not isinstance(job.get("slot"), str):
                    raise ValueError("job requires slot")
                payload = job["payload"]
                content_key = "prompt" if job["kind"] == "completion" else "messages"
                if content_key not in payload or not isinstance(payload.get("system", ""), str):
                    raise ValueError("job requires prompt/messages and a string system instruction")
                if not isinstance(payload.get("max_output_tokens"), int):
                    raise ValueError("job requires explicit max_output_tokens")
                if payload["max_output_tokens"] <= 0:
                    raise ValueError("max_output_tokens must be positive")
                immutable = {k: job[k] for k in ("id", "slot", "kind", "payload")}
                immutable["meta"] = job.get("meta", {})
                hashed = digest(immutable)
                old = self.db.execute(
                    "SELECT immutable_hash FROM jobs WHERE id=?", (job["id"],)
                ).fetchone()
                if old:
                    if old["immutable_hash"] != hashed:
                        raise ValueError(f"immutable job collision: {job['id']}")
                    continue
                self.db.execute(
                    "INSERT INTO jobs(id,slot,kind,payload,meta,immutable_hash,prompt_hash,"
                    "system_hash) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        job["id"],
                        job["slot"],
                        job["kind"],
                        canonical(payload),
                        canonical(immutable["meta"]),
                        hashed,
                        digest(payload[content_key]),
                        digest(payload.get("system", "")),
                    ),
                )
                added += 1
            limit = self.setting("max_logical_calls")
            if limit is not None:
                count = self.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                if count > limit:
                    raise ValueError("frozen logical-call budget exceeded")
        return added

    @staticmethod
    def _job(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for key in ("payload", "meta", "result", "last_error"):
            if data[key] is not None:
                data[key] = json.loads(data[key])
        return data

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job(row) if row else None

    def rows(self, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM jobs"
        params = ()
        if status is not None:
            sql += " WHERE status=?"
            params = (status,)
        return [self._job(r) for r in self.db.execute(sql + " ORDER BY seq", params)]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(("pending", "running", "succeeded", "failed"), 0)
        counts.update(dict(self.db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status")))
        counts["total"] = sum(counts.values())
        counts["attempts"] = self.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        return counts

    def setting(self, key: str) -> Any:
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_once(self, key: str, value: Any) -> None:
        old = self.setting(key)
        if old is not None and old != value:
            raise ValueError(f"frozen runtime setting changed: {key}")
        self.db.execute("INSERT OR IGNORE INTO settings VALUES(?,?)", (key, canonical(value)))

    def event(self, at: float, job_id: str | None, action: str, body: Any) -> None:
        self.db.execute(
            "INSERT INTO events(timestamp,job_id,action,body) VALUES(?,?,?,?)",
            (at, job_id, action, canonical(body)),
        )

    def close(self) -> None:
        self.db.close()


def run_subprocess(request: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
    """One process per one provider attempt; subprocess.run kills and reaps on timeout."""
    start = time.monotonic()
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "engine.breadth.call_worker"],
            input=canonical(request),
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=timeout_seconds,
            check=False,
        )
        if completed.returncode:
            output = {"ok": False, "error": {"type": "WorkerExit", "code": "nonzero_exit"}}
        else:
            output = json.loads(completed.stdout)
            if not isinstance(output, dict) or not isinstance(output.get("ok"), bool):
                raise ValueError("invalid worker protocol")
    except subprocess.TimeoutExpired:
        output = {"ok": False, "error": {"type": "Timeout", "code": "parent_deadline"}}
    except (ValueError, OSError):
        output = {"ok": False, "error": {"type": "WorkerProtocol", "code": "invalid_output"}}
    output["elapsed_seconds"] = time.monotonic() - start
    return output


class Scheduler:
    """One shared scheduler for every track, protected from concurrent launch/resume."""

    def __init__(
        self,
        store: Store,
        config_path: str | Path = ROOT / "config/breadth_preflight.yaml",
        models_path: str | Path = ROOT / "config/models.yaml",
        *,
        executor: Callable[[dict[str, Any], float], dict[str, Any]] = run_subprocess,
        clock: Callable[[], float] = time.time,
    ):
        self.store, self.clock, self.execute = store, clock, executor
        self._lock = open(str(store.path) + ".scheduler.lock", "a+")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError("a scheduler already owns this study database") from None
        self._closed = False
        try:
            cfg = yaml.safe_load(Path(config_path).read_text())
            models = yaml.safe_load(Path(models_path).read_text())
            self.cfg = cfg["scheduler"]
            if self.cfg["total_attempts_per_call"] != 2:
                raise ValueError("breadth protocol permits exactly two total attempts")
            if not 0 < self.cfg["per_attempt_timeout_seconds"] <= 60:
                raise ValueError("breadth attempt deadline must be within 60 seconds")
            if not 0 < self.cfg["total_live_compute_cutoff_hours"] <= 6:
                raise ValueError("breadth live-compute deadline must be within six hours")
            for key in (
                "vertex_workers",
                "vertex_requests_per_minute",
                "bedrock_workers_per_model",
                "bedrock_requests_per_minute_per_model",
                "failure_window_calls",
                "provider_failure_stop_after_consecutive",
            ):
                if not isinstance(self.cfg[key], int) or self.cfg[key] < 1:
                    raise ValueError(f"positive integer scheduler setting required: {key}")
            allowed = cfg["preflight_probe"]["slots"]
            defaults = models.get("defaults", {})
            self.models = {}
            for slot in allowed:
                raw = models["victims"][slot]
                self.models[slot] = {
                    k: raw[k]
                    for k in (
                        "provider",
                        "model",
                        "reasoning_effort",
                        "thinking_budget",
                        "aws_profile",
                    )
                    if k in raw
                }
                resolved = self.models[slot]
                if resolved["provider"] not in {"vertex", "bedrock"}:
                    raise ValueError("unsupported breadth provider")
                resolved["temperature"] = raw.get("temperature", defaults.get("temperature", 0.0))
                if resolved["provider"] == "vertex":
                    resolved["location"] = raw.get(
                        "location", defaults.get("location", "us-central1")
                    )
                else:
                    resolved["region"] = raw.get("region", defaults.get("aws_region", "us-east-1"))
            with store.db:
                store.set_once("scheduler_config", self.cfg)
                store.set_once("model_config", self.models)
                for key in ("max_logical_calls", "max_provider_attempts"):
                    if key in self.cfg:
                        store.set_once(key, self.cfg[key])
                limit = store.setting("max_logical_calls")
                if limit is not None and store.counts()["total"] > limit:
                    raise ValueError("existing jobs exceed frozen budget")
            self.active: dict[Future, tuple[str, int, str]] = {}
            max_workers = (
                self.cfg["vertex_workers"]
                + len(self.models) * self.cfg["bedrock_workers_per_model"]
            )
            self._threads = ThreadPoolExecutor(max_workers=max_workers)
            self._recover_interrupted()
            self._ledger = store.path.parent / "calls.jsonl"
            self._ledger_cursor = self._validate_ledger()
            self._flush_ledger()
        except Exception:
            self._lock.close()
            raise

    def pool(self, slot: str) -> str:
        spec = self.models[slot]
        # Reasoning-low/high intentionally share their model ID's pool.
        return "vertex" if spec["provider"] == "vertex" else f"bedrock:{spec['model']}"

    @property
    def stopped_queues(self) -> dict[str, str]:
        return dict(self.store.db.execute("SELECT pool,reason FROM stopped_pools"))

    @property
    def cutoff(self) -> bool:
        deadline = self.store.setting("deadline_at")
        return deadline is not None and self.clock() >= deadline

    def _stop(self, pool: str, reason: str) -> None:
        cursor = self.store.db.execute(
            "INSERT OR IGNORE INTO stopped_pools VALUES(?,?,?)", (pool, self.clock(), reason)
        )
        if cursor.rowcount:
            self.store.event(self.clock(), None, "queue_stopped", {"pool": pool, "reason": reason})

    def _breaker(self, pool: str) -> None:
        window = self.cfg["failure_window_calls"]
        recent = [
            r[0]
            for r in self.store.db.execute(
                "SELECT outcome FROM attempts WHERE pool=? AND outcome!='running' "
                "ORDER BY finished_at DESC,rowid DESC LIMIT ?",
                (pool, window),
            )
        ]
        consecutive = self.cfg["provider_failure_stop_after_consecutive"]
        if len(recent) >= consecutive and all(x != "succeeded" for x in recent[:consecutive]):
            self._stop(pool, "consecutive_failures")
        elif (
            len(recent) == window
            and sum(x != "succeeded" for x in recent) / window > self.cfg["failure_fraction_stop"]
        ):
            self._stop(pool, "failure_window_fraction")

    def _recover_interrupted(self) -> None:
        with self.store.db:
            for row in self.store.db.execute(
                "SELECT * FROM attempts WHERE outcome='running'"
            ).fetchall():
                error = {"type": "Interrupted", "code": "unknown_provider_outcome"}
                now = self.clock()
                self.store.db.execute(
                    "UPDATE attempts SET outcome='interrupted',finished_at=?,"
                    "elapsed_seconds=?,error=? "
                    "WHERE job_id=? AND number=?",
                    (
                        now,
                        max(0, now - row["started_at"]),
                        canonical(error),
                        row["job_id"],
                        row["number"],
                    ),
                )
                status = "pending" if row["number"] < 2 else "failed"
                self.store.db.execute(
                    "UPDATE jobs SET status=?,last_error=? WHERE id=?",
                    (status, canonical(error), row["job_id"]),
                )
                self.store.event(
                    now,
                    row["job_id"],
                    "interrupted",
                    {
                        "attempt": row["number"],
                        "error": error,
                        "status": status,
                        "charged_attempt": True,
                    },
                )
                self._breaker(row["pool"])

    def _validate_ledger(self) -> int:
        """Repair only a truncated derived last line; SQLite retains the authoritative event."""
        if not self._ledger.exists():
            return 0
        last = 0
        with self._ledger.open("rb+") as handle:
            while line := handle.readline():
                end = handle.tell()
                if not line.endswith(b"\n"):
                    handle.truncate(end - len(line))
                    break
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if handle.read(1):
                        raise ValueError("corrupt nonterminal event-ledger line") from None
                    handle.truncate(end - len(line))
                    break
                if record["event_id"] != last + 1:
                    raise ValueError("noncontiguous event ledger")
                last = record["event_id"]
        maximum = self.store.db.execute("SELECT COALESCE(MAX(event_id),0) FROM events").fetchone()[
            0
        ]
        if last > maximum:
            raise ValueError("event ledger exceeds authoritative database")
        return last

    def _flush_ledger(self) -> None:
        rows = self.store.db.execute(
            "SELECT * FROM events WHERE event_id>? ORDER BY event_id", (self._ledger_cursor,)
        ).fetchall()
        if not rows:
            return
        with self._ledger.open("a", encoding="utf-8") as handle:
            for row in rows:
                value = dict(row)
                value["body"] = json.loads(value["body"])
                handle.write(canonical(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._ledger_cursor = rows[-1]["event_id"]

    def _capacity(self, pool: str, now: float) -> bool:
        vertex = pool == "vertex"
        worker_key = "vertex_workers" if vertex else "bedrock_workers_per_model"
        rpm_key = (
            "vertex_requests_per_minute" if vertex else "bedrock_requests_per_minute_per_model"
        )
        active = Counter(entry[2] for entry in self.active.values())
        # A crashed parent may leave its child alive until the child's own hard deadline.
        # Conservatively reserve its slot until then, including across immediate restarts.
        interrupted = self.store.db.execute(
            "SELECT COUNT(*) FROM attempts WHERE pool=? AND outcome='interrupted' "
            "AND started_at>?",
            (pool, now - self.cfg["per_attempt_timeout_seconds"]),
        ).fetchone()[0]
        if active[pool] + interrupted >= self.cfg[worker_key]:
            return False
        recent = self.store.db.execute(
            "SELECT COUNT(*) FROM attempts WHERE pool=? AND started_at>?", (pool, now - 60)
        ).fetchone()[0]
        return recent < self.cfg[rpm_key]

    def _claim(self, job: dict[str, Any], pool: str, now: float, lane: str | None = None) -> int:
        number = job["attempts"] + 1
        with self.store.db:
            if self.store.setting("first_dispatch_at") is None:
                self.store.set_once("first_dispatch_at", now)
                self.store.set_once(
                    "deadline_at", now + self.cfg["total_live_compute_cutoff_hours"] * 3600
                )
            changed = self.store.db.execute(
                "UPDATE jobs SET status='running',attempts=? "
                "WHERE id=? AND status='pending' AND attempts=?",
                (number, job["id"], job["attempts"]),
            ).rowcount
            if changed != 1 or number > 2:
                raise RuntimeError("invalid attempt claim")
            self.store.db.execute(
                "INSERT INTO attempts(job_id,number,pool,started_at,outcome) "
                "VALUES(?,?,?,?,'running')",
                (job["id"], number, pool, now),
            )
            if lane is not None:
                self.store.db.execute(
                    "INSERT INTO settings(key,value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    ("fair_cursor:" + pool, canonical(lane)),
                )
            self.store.event(
                now,
                job["id"],
                "claimed",
                {
                    "attempt": number,
                    "pool": pool,
                    "scheduling_lane": lane,
                    "job": job,
                    "model_config": self.models[job["slot"]],
                    "sdk_max_attempts": 1,
                    "timeout_seconds": self.cfg["per_attempt_timeout_seconds"],
                },
            )
        return number

    def _finish(self, entry: tuple[str, int, str], output: dict[str, Any]) -> None:
        job_id, number, pool = entry
        ok = output["ok"]
        status = "succeeded" if ok else ("pending" if number < 2 else "failed")
        result = output.get("result") if ok else None
        error = output.get("error") if not ok else None
        now = self.clock()
        with self.store.db:
            self.store.db.execute(
                "UPDATE attempts SET finished_at=?,outcome=?,elapsed_seconds=?,error=?,result=? "
                "WHERE job_id=? AND number=? AND outcome='running'",
                (
                    now,
                    "succeeded" if ok else "failed",
                    output.get("elapsed_seconds"),
                    canonical(error) if error else None,
                    canonical(result) if result is not None else None,
                    job_id,
                    number,
                ),
            )
            self.store.db.execute(
                "UPDATE jobs SET status=?,result=?,last_error=? WHERE id=?",
                (
                    status,
                    canonical(result) if result is not None else None,
                    canonical(error) if error else None,
                    job_id,
                ),
            )
            self.store.event(
                now, job_id, "finished", {"attempt": number, "status": status, **output}
            )
            self._breaker(pool)

    def tick(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("scheduler is closed")
        completed = 0
        for future, entry in list(self.active.items()):
            if not future.done():
                continue
            try:
                result = future.result()
            except Exception:
                result = {"ok": False, "error": {"type": "WorkerFailure", "code": "executor_error"}}
            self._finish(entry, result)
            del self.active[future]
            completed += 1
        dispatched = 0
        # Keep large prompts out of the scan. Only dispatchable jobs are materialized.
        pending = self.store.db.execute(
            "SELECT id,slot,kind,json_extract(meta,'$.stage') AS stage,"
            "json_extract(meta,'$.corpus') AS corpus,json_extract(meta,'$.view') AS view,"
            "json_extract(meta,'$.config') AS config "
            "FROM jobs WHERE status='pending' ORDER BY seq"
        ).fetchall()
        stopped = self.stopped_queues
        queues: dict[str, dict[str, deque]] = defaultdict(lambda: defaultdict(deque))
        for item in pending:
            if item["slot"] not in self.models:
                raise ValueError(f"slot outside frozen scope: {item['slot']}")
            if item["kind"] == "chat" and self.models[item["slot"]]["provider"] != "bedrock":
                raise ValueError("planned chat jobs must use Bedrock")
            lane = canonical(
                [item[key] or "" for key in ("slot", "stage", "corpus", "view", "config")]
            )
            queues[self.pool(item["slot"])][lane].append(item)
        attempt_count = self.store.counts()["attempts"]
        maximum = self.store.setting("max_provider_attempts")
        deadline = self.store.setting("deadline_at")
        for pool, lanes in sorted(queues.items()):
            if pool in stopped or "all" in stopped:
                continue
            while lanes:
                now = self.clock()
                if deadline is not None and now >= deadline:
                    with self.store.db:
                        if self.store.setting("cutoff_recorded") is None:
                            self.store.set_once("cutoff_recorded", True)
                            self.store.event(
                                now, None, "dispatch_cutoff", {"pending": len(pending)}
                            )
                    break
                if maximum is not None and attempt_count >= maximum:
                    with self.store.db:
                        self._stop("all", "provider_attempt_budget")
                    break
                if not self._capacity(pool, now):
                    break
                # Persisted round-robin avoids a long low-reasoning translation queue
                # starving later high-reasoning victims, or originals starving checks.
                names = sorted(lanes)
                cursor = self.store.setting("fair_cursor:" + pool) or ""
                lane = names[bisect_right(names, cursor) % len(names)]
                item = lanes[lane].popleft()
                if not lanes[lane]:
                    del lanes[lane]
                job = self.store.get(item["id"])
                assert job is not None
                number = self._claim(job, pool, now, lane)
                if deadline is None:
                    deadline = self.store.setting("deadline_at")
                timeout = self.cfg["per_attempt_timeout_seconds"]
                request = {
                    "kind": job["kind"],
                    "payload": job["payload"],
                    "model_config": self.models[job["slot"]],
                    "timeout_seconds": timeout,
                    "deadline_at": now + timeout,
                }
                future = self._threads.submit(self.execute, request, timeout)
                self.active[future] = (job["id"], number, pool)
                dispatched += 1
                attempt_count += 1
        self._flush_ledger()
        counts = self.store.counts()
        remaining = self.store.db.execute(
            "SELECT DISTINCT slot FROM jobs WHERE status='pending'"
        ).fetchall()
        blocked = (
            bool(remaining)
            and not self.active
            and (
                self.cutoff
                or "all" in self.stopped_queues
                or all(self.pool(j["slot"]) in self.stopped_queues for j in remaining)
            )
        )
        return {
            "dispatched": dispatched,
            "completed": completed,
            "active": len(self.active),
            "pending": counts["pending"],
            "blocked": blocked,
            "cutoff": self.cutoff,
            "stopped_queues": self.stopped_queues,
        }

    def run_until_idle(self, poll_seconds: float = 0.1) -> dict[str, int]:
        while True:
            state = self.tick()
            if not state["active"] and (not state["pending"] or state["blocked"]):
                return self.store.counts()
            time.sleep(poll_seconds)

    def close(self) -> None:
        if self._closed:
            return
        # Do not dispatch more while closing. Each process already has a hard deadline.
        self._threads.shutdown(wait=True)
        for future, entry in list(self.active.items()):
            try:
                output = future.result()
            except Exception:
                output = {"ok": False, "error": {"type": "WorkerFailure", "code": "executor_error"}}
            self._finish(entry, output)
            del self.active[future]
        self._flush_ledger()
        fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
        self._lock.close()
        self._closed = True

    def __enter__(self) -> Scheduler:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
