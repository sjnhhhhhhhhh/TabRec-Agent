"""Concurrency, lifetime, and evidence-hygiene fixes across the pipeline."""

import json
import threading
from pathlib import Path

from tabrec_agent import runtime
from tabrec_agent.integrations import header_parser
from tabrec_agent.nodes.answer_agent import _execution_view
from tabrec_agent.nodes.output_review import _review_execution_view


def test_cache_writes_from_many_threads_keep_every_entry(tmp_path, monkeypatch):
    """The backend is a ThreadingHTTPServer, so this is the real access pattern.

    The old writer used one fixed ".tmp" name for every writer and did the
    read-modify-write without a lock, so concurrent writers overwrote each
    other's temporary file and dropped each other's entries.
    """
    cache = tmp_path / "header_plans.json"
    monkeypatch.setattr(header_parser, "_cache_path", lambda: cache)

    workbooks = []
    for index in range(24):
        workbook = tmp_path / f"wb_{index}.xlsx"
        workbook.write_text(str(index), encoding="utf-8")
        workbooks.append(workbook)

    def write(index: int) -> None:
        header_parser.cache_header_parse_plan(
            workbooks[index], "Sheet1", {"header_row": index}
        )

    threads = [threading.Thread(target=write, args=(i,)) for i in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert len(stored) == 24
    assert not list(cache.parent.glob("*.tmp"))


def test_an_abandoned_pending_run_is_expired(monkeypatch):
    runtime.PENDING_PERFORMANCE.clear()
    runtime.PENDING_REACT_ENGINES.clear()
    runtime.PENDING_STARTED_AT.clear()

    runtime.PENDING_PERFORMANCE["abandoned"] = {"total_elapsed_ms": 1}
    runtime.PENDING_REACT_ENGINES["abandoned"] = "legacy"
    runtime.PENDING_STARTED_AT["abandoned"] = 0.0

    expired = runtime._expire_pending(now=runtime.PENDING_TTL_SECONDS + 1)

    assert expired == ["abandoned"]
    assert not runtime.PENDING_PERFORMANCE
    assert not runtime.PENDING_REACT_ENGINES
    assert not runtime.PENDING_STARTED_AT


def test_a_fresh_pending_run_survives():
    runtime.PENDING_STARTED_AT.clear()
    runtime.PENDING_STARTED_AT["live"] = 100.0

    assert runtime._expire_pending(now=110.0) == []
    assert "live" in runtime.PENDING_STARTED_AT


def test_preview_rows_are_not_offered_to_the_answer_writer():
    view = _execution_view(
        {
            "evidence_source": "source_preview",
            "evidence_rows": [{"城市": "上海"}],
            "result_rows": [{"value": 1}],
        }
    )

    assert "evidence_rows" not in view
    assert "不能作为答案依据" in view["evidence_note"]
    assert view["result_rows"] == [{"value": 1}]


def test_preview_rows_are_not_offered_to_the_reviewer():
    view = _review_execution_view(
        {"evidence_source": "source_preview", "evidence_rows": [{"城市": "上海"}]}
    )

    assert "evidence_rows" not in view
    assert "不能作为答案依据" in view["evidence_note"]


def test_real_evidence_still_reaches_both():
    payload = {
        "evidence_source": "explicit_source_rows",
        "evidence_rows": [{"_source_row": 3, "城市": "上海"}],
    }

    assert _execution_view(payload)["evidence_rows"] == payload["evidence_rows"]
    assert _review_execution_view(payload)["evidence_rows"] == payload["evidence_rows"]
