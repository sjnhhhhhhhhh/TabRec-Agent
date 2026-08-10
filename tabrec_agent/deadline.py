"""Request-level wall-clock budget shared by every blocking call in a run.

Before this existed, every timeout in the system was an *absolute* per-call value:
a single LLM request could not exceed ``planner_timeout_seconds``, but nothing
bounded a run as a whole. A planned Pro run is allowed several stages and each
stage is a complete inner ReAct loop, so the worst case multiplied out to tens of
minutes with the HTTP connection held open the entire time.

The budget lives in a ContextVar for the same reason ``_CURRENT_METRICS`` does:
threads do not inherit context, so each ThreadingHTTPServer request thread gets
its own deadline without any function having to thread it through its signature.

Two ways to consume it:

* ``bounded_timeout(nominal)`` shrinks a per-call timeout so the call cannot
  overrun the request. Use it wherever a socket timeout is passed.
* ``remaining_seconds()`` / ``deadline_exceeded()`` are non-raising probes for
  graph nodes that would rather stop cleanly and answer with partial results
  than have an exception thrown through them.

Work handed to another thread (the retrieval isolation pool) will not see this
ContextVar, so those call sites must read the budget here and pass it explicitly.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator


class DeadlineExceeded(TimeoutError):
    """Raised when a run has no wall-clock budget left to start another call."""


_DEADLINE: ContextVar[float | None] = ContextVar("tabrec_request_deadline", default=None)

# A socket timeout below this is not worth attempting: the TLS handshake to
# DashScope alone costs a good fraction of a second, so a shorter budget buys a
# guaranteed timeout instead of an answer.
MIN_USEFUL_TIMEOUT_SECONDS = 1.0


@contextmanager
def request_deadline(total_seconds: float | None) -> Iterator[None]:
    """Give the current context a wall-clock budget. ``None`` disables it."""

    deadline = None if total_seconds is None else time.monotonic() + max(0.0, total_seconds)
    token = _DEADLINE.set(deadline)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def remaining_seconds() -> float | None:
    """Seconds left in the budget, or ``None`` when no budget is set."""

    deadline = _DEADLINE.get()
    if deadline is None:
        return None
    return deadline - time.monotonic()


def deadline_exceeded() -> bool:
    remaining = remaining_seconds()
    return remaining is not None and remaining <= 0


def has_budget_for(seconds: float) -> bool:
    """Whether enough budget remains to start work expected to take ``seconds``.

    Used by loop nodes to decide against starting another stage they cannot
    finish, which is cheaper than starting one and being cut off mid-call.
    """

    remaining = remaining_seconds()
    return remaining is None or remaining >= seconds


def bounded_timeout(nominal_seconds: float) -> float:
    """Clamp a per-call timeout to what the request still has left.

    Raises ``DeadlineExceeded`` rather than returning a uselessly small timeout,
    so the caller fails fast with an accurate reason instead of reporting a
    generic socket timeout.
    """

    remaining = remaining_seconds()
    if remaining is None:
        return nominal_seconds
    if remaining < MIN_USEFUL_TIMEOUT_SECONDS:
        raise DeadlineExceeded(
            f"request wall-clock budget exhausted ({remaining:.1f}s left, "
            f"need at least {MIN_USEFUL_TIMEOUT_SECONDS:.1f}s)"
        )
    return min(nominal_seconds, remaining)
