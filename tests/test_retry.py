"""Tests for the provider retry/backoff utility."""

from __future__ import annotations

import pytest

from shared.retry import is_transient_status, with_retry


class _Transient(Exception):
    code = 503


class _BadRequest(Exception):
    code = 400


def test_retries_transient_then_succeeds():
    calls = {"n": 0}

    @with_retry((_Transient,), should_retry=is_transient_status, base_delay=0.0)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Transient()
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3


def test_non_retryable_propagates_immediately():
    calls = {"n": 0}

    @with_retry((_BadRequest,), should_retry=is_transient_status, base_delay=0.0)
    def bad() -> None:
        calls["n"] += 1
        raise _BadRequest()

    with pytest.raises(_BadRequest):
        bad()
    assert calls["n"] == 1  # not retried


def test_gives_up_after_max_attempts():
    calls = {"n": 0}

    @with_retry((_Transient,), should_retry=is_transient_status, max_attempts=3, base_delay=0.0)
    def always_fails() -> None:
        calls["n"] += 1
        raise _Transient()

    with pytest.raises(_Transient):
        always_fails()
    assert calls["n"] == 3
