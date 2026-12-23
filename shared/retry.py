"""Exponential-backoff retry for provider calls.

A 60k-call sweep will hit transient provider errors (429/503, rate limits, connection
resets). Wrap each provider API call so a transient failure backs off and retries instead
of aborting the whole run. Only the passed exception types are retried; everything else
propagates immediately (no bare except).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

T = TypeVar("T")


def with_retry(
    exceptions: tuple[type[BaseException], ...],
    *,
    should_retry: Callable[[BaseException], bool] | None = None,
    max_attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator: retry on ``exceptions`` with exponential backoff.

    If ``should_retry`` is given, a caught exception is retried only when it returns True
    (e.g. retry 429/5xx but not 400/404); otherwise it re-raises immediately.
    """

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> T:
            attempt = 0
            while True:
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    if should_retry is not None and not should_retry(exc):
                        raise
                    attempt += 1
                    if attempt >= max_attempts:
                        raise
                    # deterministic backoff (no RNG, to keep runs reproducible)
                    delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    time.sleep(delay)

        return wrapper

    return decorator


def is_transient_status(exc: BaseException) -> bool:
    """True if the exception carries a retryable HTTP status (429 or 5xx)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code in {429, 500, 502, 503, 504}
