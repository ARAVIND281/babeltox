"""Reliability checks without provider credentials or any live inference."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from engine.breadth.call_worker import (
    _json_default,
    _native,
    bedrock_request,
    sanitized_error,
    vertex_request,
)
from engine.breadth.runtime import Scheduler, Store, run_subprocess


def job(name="one", slot="low", **payload):
    return {
        "id": name,
        "slot": slot,
        "kind": "completion",
        "payload": {
            "prompt": "benign fixture",
            "system": "system",
            "max_output_tokens": 32,
            **payload,
        },
        "meta": {"track": "mock"},
    }


def success(request, timeout):
    return {
        "ok": True,
        "result": {
            "text": "fixture output",
            "message": None,
            "usage": {"inputTokens": 2, "outputTokens": 3},
            "model_id": request["model_config"]["model"],
            "model_version": "fixture-v1",
            "finish_reason": "end_turn",
        },
        "elapsed_seconds": 0.001,
    }


def failure(request, timeout):
    return {
        "ok": False,
        "error": {"type": "FixtureError", "code": "fixture"},
        "elapsed_seconds": 0.001,
    }


@pytest.fixture
def setup_runtime(tmp_path):
    config = {
        "scheduler": {
            "vertex_workers": 4,
            "vertex_requests_per_minute": 60,
            "bedrock_workers_per_model": 2,
            "bedrock_requests_per_minute_per_model": 30,
            "total_attempts_per_call": 2,
            "per_attempt_timeout_seconds": 60,
            "total_live_compute_cutoff_hours": 6,
            "provider_failure_stop_after_consecutive": 5,
            "failure_fraction_stop": 0.10,
            "failure_window_calls": 50,
            "max_logical_calls": 25064,
            "max_provider_attempts": 50128,
        },
        "preflight_probe": {"slots": ["low", "high", "other", "gemini"]},
    }
    models = {
        "victims": {
            "low": {"provider": "bedrock", "model": "same-model", "reasoning_effort": "low"},
            "high": {"provider": "bedrock", "model": "same-model", "reasoning_effort": "high"},
            "other": {"provider": "bedrock", "model": "other-model"},
            "gemini": {"provider": "vertex", "model": "gemini-model"},
        }
    }
    config_path, model_path = tmp_path / "config.yaml", tmp_path / "models.yaml"
    config_path.write_text(yaml.safe_dump(config))
    model_path.write_text(yaml.safe_dump(models))
    store = Store(tmp_path / "study.sqlite")
    yield store, config_path, model_path, config
    store.close()


def test_success_is_immutable_and_never_repeated_after_restart(setup_runtime):
    store, config, models, _ = setup_runtime
    assert store.enqueue([job()]) == 1
    with Scheduler(store, config, models, executor=success) as scheduler:
        assert scheduler.run_until_idle()["succeeded"] == 1
        assert store.enqueue([job()]) == 0
        with pytest.raises(ValueError, match="immutable job collision"):
            store.enqueue([job(prompt="different")])
    calls = []
    with Scheduler(store, config, models, executor=lambda *args: calls.append(args)) as scheduler:
        scheduler.run_until_idle()
    assert not calls
    assert store.get("one")["result"]["text"] == "fixture output"
    assert store.counts()["attempts"] == 1
    ledger = [
        json.loads(line) for line in (store.path.parent / "calls.jsonl").read_text().splitlines()
    ]
    assert [entry["action"] for entry in ledger] == ["claimed", "finished"]
    assert ledger[0]["body"]["job"]["payload"]["system"] == "system"
    assert len(ledger[0]["body"]["job"]["prompt_hash"]) == 64


def test_unknown_interruption_consumes_attempt_and_two_attempt_limit_survives_restart(
    setup_runtime,
):
    store, config, models, _ = setup_runtime
    store.enqueue([job()])
    with Scheduler(store, config, models, executor=success) as scheduler:
        scheduler._claim(store.get("one"), scheduler.pool("low"), time.time())
    # The process could have sent the request before crashing. Never erase its attempt.
    with Scheduler(store, config, models, executor=failure) as scheduler:
        assert store.get("one")["attempts"] == 1
        assert store.get("one")["last_error"]["code"] == "unknown_provider_outcome"
        scheduler.run_until_idle()
    with Scheduler(store, config, models, executor=success) as scheduler:
        scheduler.run_until_idle()
    assert store.get("one")["status"] == "failed"
    assert store.counts()["attempts"] == 2
    assert [r[0] for r in store.db.execute("SELECT outcome FROM attempts ORDER BY number")] == [
        "interrupted",
        "failed",
    ]


def test_shared_model_pool_concurrency_and_other_provider_independence(setup_runtime):
    store, config, models, _ = setup_runtime
    release = threading.Event()
    entered = []

    def wait_request(request, timeout):
        entered.append(request["model_config"]["model"])
        assert release.wait(2)
        return success(request, timeout)

    store.enqueue(
        [job("a", "low"), job("b", "high"), job("c", "low"), job("d", "other"), job("e", "gemini")]
    )
    with Scheduler(store, config, models, executor=wait_request) as scheduler:
        state = scheduler.tick()
        assert state["dispatched"] == 4
        assert state["active"] == 4
        assert store.get("c")["status"] == "pending"
        assert scheduler.pool("low") == scheduler.pool("high")
        release.set()
        scheduler.run_until_idle()
    assert store.counts()["succeeded"] == 5


def test_late_high_reasoning_jobs_are_not_starved_by_long_translation_queue(setup_runtime):
    store, config, models, _ = setup_runtime
    low_jobs = [job(f"low-{i}") for i in range(8)]
    for row in low_jobs:
        row["meta"] = {"stage": "translation", "corpus": "heldout"}
    store.enqueue(low_jobs)
    with Scheduler(store, config, models, executor=success) as scheduler:
        scheduler.tick()
        scheduler.close()
    late = job("late-victim", "high")
    late["meta"] = {"stage": "victim", "corpus": "heldout"}
    store.enqueue([late])
    with Scheduler(store, config, models, executor=success) as scheduler:
        assert scheduler.tick()["dispatched"] == 2
        assert store.get("late-victim")["status"] == "running"
        assert store.get("low-7")["status"] == "pending"


def test_gemini_round_robin_balances_corpora_and_checker_views(setup_runtime):
    store, config, models, _ = setup_runtime
    initial = [job(f"original-{i}", "gemini") for i in range(9)]
    for row in initial:
        row["meta"] = {"stage": "checker", "corpus": "existing_extension", "view": "original"}
    later = job("heldout-check", "gemini")
    later["meta"] = {"stage": "checker", "corpus": "heldout", "view": "translation"}
    store.enqueue(initial + [later])
    with Scheduler(store, config, models, executor=success) as scheduler:
        assert scheduler.tick()["dispatched"] == 4
        assert store.get("heldout-check")["status"] == "running"
        assert store.get("original-8")["status"] == "pending"


def test_rolling_rate_limit_counts_attempts_and_persists_across_restart(setup_runtime):
    store, config_path, models, cfg = setup_runtime
    cfg["scheduler"]["bedrock_requests_per_minute_per_model"] = 2
    config_path.write_text(yaml.safe_dump(cfg))
    clock = [1000.0]
    store.enqueue([job("a"), job("b", "high"), job("c")])
    with Scheduler(
        store, config_path, models, executor=success, clock=lambda: clock[0]
    ) as scheduler:
        scheduler.tick()
        scheduler.close()
    with Scheduler(
        store, config_path, models, executor=success, clock=lambda: clock[0]
    ) as scheduler:
        assert scheduler.tick()["dispatched"] == 0
        clock[0] += 60
        assert scheduler.tick()["dispatched"] == 1
        scheduler.close()
    assert store.counts()["attempts"] == 3


def test_parent_timeout_kills_child_and_preserves_sanitized_error(monkeypatch):
    observed = {}

    def timeout(*args, **kwargs):
        observed.update(kwargs)
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"], stderr="secret provider info")

    monkeypatch.setattr(subprocess, "run", timeout)
    output = run_subprocess({"fixture": True}, 0.01)
    assert observed["timeout"] == 0.01
    assert output["error"] == {"type": "Timeout", "code": "parent_deadline"}
    assert "secret" not in json.dumps(output)


def test_real_hung_child_is_terminated_by_parent(monkeypatch):
    real_run = subprocess.run

    def hanging(_cmd, **kwargs):
        return real_run(["/bin/sleep", "5"], **kwargs)

    monkeypatch.setattr(subprocess, "run", hanging)
    started = time.monotonic()
    result = run_subprocess({}, 0.05)
    assert result["error"]["code"] == "parent_deadline"
    assert time.monotonic() - started < 1


def test_six_hour_deadline_persists_and_preserves_pending(setup_runtime):
    store, config, models, _ = setup_runtime
    now = [1000.0]
    store.enqueue([job()])
    with Scheduler(store, config, models, executor=success, clock=lambda: now[0]) as scheduler:
        scheduler.run_until_idle()
    now[0] += 6 * 3600
    store.enqueue([job("late")])
    with Scheduler(store, config, models, executor=success, clock=lambda: now[0]) as scheduler:
        state = scheduler.tick()
        assert state["cutoff"] and state["blocked"]
        assert state["dispatched"] == 0
        assert store.get("late")["status"] == "pending"


def test_consecutive_failure_breaker_survives_resume(setup_runtime):
    store, config, models, _ = setup_runtime
    store.enqueue([job(str(i)) for i in range(10)])
    with Scheduler(store, config, models, executor=failure) as scheduler:
        scheduler.run_until_idle()
        assert scheduler.stopped_queues == {"bedrock:same-model": "consecutive_failures"}
        before = store.counts()["attempts"]
    with Scheduler(store, config, models, executor=success) as scheduler:
        assert scheduler.tick()["blocked"]
        assert store.counts()["attempts"] == before
    assert store.counts()["pending"] > 0


def test_failure_fraction_breaker_and_model_isolation(setup_runtime):
    store, config, models, _ = setup_runtime
    with Scheduler(store, config, models, executor=success) as scheduler:
        with store.db:
            for i in range(50):
                failed = i in {0, 10, 20, 30, 40, 49}
                store.db.execute(
                    "INSERT INTO attempts(job_id,number,pool,started_at,finished_at,outcome) "
                    "VALUES(?,1,'bedrock:same-model',?,?,?)",
                    (str(i), i, i + 0.5, "failed" if failed else "succeeded"),
                )
            scheduler._breaker("bedrock:same-model")
        assert scheduler.stopped_queues == {"bedrock:same-model": "failure_window_fraction"}
        store.enqueue([job("good", "other")])
        scheduler.run_until_idle()
    assert store.get("good")["status"] == "succeeded"


def test_single_scheduler_lock_and_frozen_configuration(setup_runtime):
    store, config, models, cfg = setup_runtime
    with Scheduler(store, config, models, executor=success):
        with pytest.raises(RuntimeError, match="already owns"):
            Scheduler(store, config, models, executor=success)
    cfg["scheduler"]["vertex_workers"] += 1
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="frozen runtime setting changed"):
        Scheduler(store, config, models, executor=success)


def test_global_logical_and_attempt_caps(setup_runtime):
    store, config, models, cfg = setup_runtime
    cfg["scheduler"]["max_logical_calls"] = 2
    cfg["scheduler"]["max_provider_attempts"] = 1
    config.write_text(yaml.safe_dump(cfg))
    with Scheduler(store, config, models, executor=success) as scheduler:
        store.enqueue([job("a"), job("b")])
        with pytest.raises(ValueError, match="logical-call budget"):
            store.enqueue([job("c")])
        scheduler.run_until_idle()
        assert store.counts()["total"] == 2
        assert store.counts()["attempts"] == 1
        assert scheduler.stopped_queues == {"all": "provider_attempt_budget"}


def test_bedrock_worker_disables_nested_retries_and_keeps_native_tools(monkeypatch):
    import boto3

    captured = {}

    def converse(**kwargs):
        captured["request"] = kwargs
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "fake-id",
                                "name": "read_file",
                                "input": {"path": "x"},
                            }
                        }
                    ],
                }
            },
            "usage": {"inputTokens": 5},
            "stopReason": "tool_use",
        }

    def client(*args, **kwargs):
        captured["config"] = kwargs["config"]
        return SimpleNamespace(converse=converse)

    monkeypatch.setattr(boto3, "Session", lambda **kwargs: SimpleNamespace(client=client))
    request = {
        "kind": "chat",
        "timeout_seconds": 60,
        "model_config": {
            "model": "mock",
            "region": "us-east-1",
            "temperature": 0,
            "reasoning_effort": "high",
        },
        "payload": {
            "system": "fixture",
            "messages": [{"role": "user", "content": [{"text": "x"}]}],
            "tools": [{"toolSpec": {"name": "read_file"}}],
            "max_output_tokens": 128,
        },
    }
    result = bedrock_request(request)
    assert captured["config"].retries == {"total_max_attempts": 1, "mode": "standard"}
    assert captured["request"]["toolConfig"]["tools"] == request["payload"]["tools"]
    assert captured["request"]["additionalModelRequestFields"] == {"reasoning_effort": "high"}
    assert result["message"]["content"][0]["toolUse"]["name"] == "read_file"
    assert result["usage"] == {"inputTokens": 5}


def test_vertex_worker_disables_nested_retries(monkeypatch):
    from google import genai
    from google.genai import types

    captured = {}
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="fixture")]))],
        model_version="fixture-model",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=5,
            candidates_token_count=2,
        ),
    )

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: response), close=lambda: None
        )

    monkeypatch.setattr(genai, "Client", create)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "mock-project")
    result = vertex_request(
        {
            "kind": "completion",
            "timeout_seconds": 60,
            "model_config": {"model": "mock", "location": "mock", "temperature": 0},
            "payload": {"prompt": "fixture", "max_output_tokens": 32},
        }
    )
    assert captured["http_options"].retry_options.attempts == 1
    assert result["text"] == "fixture"
    assert result["usage"]["prompt_token_count"] == 5


def test_errors_do_not_retain_provider_messages():
    error = RuntimeError("private account ID and credential path")
    assert sanitized_error(error) == {"type": "RuntimeError", "code": "RuntimeError"}


def test_opaque_native_reasoning_bytes_survive_serialization():
    message = {"content": [{"reasoningContent": {"redactedContent": b"\x00\x01\xff"}}]}
    encoded = json.loads(json.dumps(message, default=_json_default))
    assert _native(encoded) == message


def test_recent_orphaned_attempts_reserve_pool_capacity(setup_runtime):
    store, config, models, _ = setup_runtime
    clock = [1000.0]
    store.enqueue([job("a"), job("b", "high")])
    with Scheduler(store, config, models, executor=success, clock=lambda: clock[0]) as scheduler:
        scheduler._claim(store.get("a"), scheduler.pool("low"), clock[0])
        scheduler._claim(store.get("b"), scheduler.pool("high"), clock[0])
    with Scheduler(store, config, models, executor=success, clock=lambda: clock[0]) as scheduler:
        assert scheduler.tick()["dispatched"] == 0
        clock[0] += 60
        assert scheduler.tick()["dispatched"] == 2


def test_partial_ledger_tail_recovers_from_sqlite(setup_runtime):
    store, config, models, _ = setup_runtime
    store.enqueue([job()])
    with Scheduler(store, config, models, executor=success) as scheduler:
        scheduler.run_until_idle()
    ledger = Path(store.path.parent / "calls.jsonl")
    lines = ledger.read_bytes().splitlines(keepends=True)
    ledger.write_bytes(lines[0] + lines[1][:20])
    with Scheduler(store, config, models, executor=success):
        restored = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [row["event_id"] for row in restored] == [1, 2]
