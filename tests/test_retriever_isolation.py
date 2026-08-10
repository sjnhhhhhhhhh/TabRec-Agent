"""The cloud retriever is third-party code; the only ceiling we own is on our side."""

import threading
import time

import pytest

from tabrec_agent.deadline import request_deadline
from tabrec_agent.integrations import mimo_rag
from tabrec_agent.integrations.mimo_rag import (
    RetrieverCapacityExceeded,
    _resolve_retriever_timeout,
    _with_retriever_timeout,
)


def test_a_hung_retriever_stops_being_waited_on():
    def never_returns():
        time.sleep(30)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        _with_retriever_timeout(never_returns, timeout_seconds=0.2)

    assert time.monotonic() - started < 5, "we waited for the upstream call to finish"


def test_a_fast_retriever_is_returned_untouched():
    assert _with_retriever_timeout(lambda: "hits", timeout_seconds=5.0) == "hits"


def test_the_pool_sheds_load_instead_of_growing_threads(monkeypatch):
    """A hung upstream must not let each new request spawn another stuck thread."""
    monkeypatch.setattr(mimo_rag, "_RETRIEVER_SLOTS", 2)
    monkeypatch.setattr(mimo_rag, "_retriever_slots", threading.Semaphore(2))

    release = threading.Event()

    def blocks_until_released():
        release.wait(10)

    try:
        for _ in range(2):
            with pytest.raises(TimeoutError):
                _with_retriever_timeout(blocks_until_released, timeout_seconds=0.1)

        # Both slots are still held by the calls we gave up waiting on, because a
        # blocked socket read cannot be cancelled. The next caller is rejected
        # rather than queued, so search() degrades to the lexical index.
        with pytest.raises(RetrieverCapacityExceeded):
            _with_retriever_timeout(lambda: "hits", timeout_seconds=1.0)
    finally:
        release.set()


def test_a_slot_is_returned_when_the_work_finishes_not_when_we_give_up(monkeypatch):
    monkeypatch.setattr(mimo_rag, "_RETRIEVER_SLOTS", 1)
    monkeypatch.setattr(mimo_rag, "_retriever_slots", threading.Semaphore(1))

    release = threading.Event()
    with pytest.raises(TimeoutError):
        _with_retriever_timeout(lambda: release.wait(10), timeout_seconds=0.1)

    release.set()
    # Give the done-callback a moment to run, then the slot must be reusable.
    for _ in range(100):
        try:
            assert _with_retriever_timeout(lambda: "hits", timeout_seconds=1.0) == "hits"
            return
        except RetrieverCapacityExceeded:
            time.sleep(0.02)
    pytest.fail("the slot was never released after the work completed")


def test_retrieval_timeout_never_exceeds_the_request_budget():
    with request_deadline(3.0):
        assert _resolve_retriever_timeout(25.0) == pytest.approx(3.0, abs=0.2)


def test_retrieval_timeout_is_used_as_is_without_a_request_budget():
    assert _resolve_retriever_timeout(25.0) == 25.0
