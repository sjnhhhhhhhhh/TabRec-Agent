"""Concurrency, lifetime, and evidence-hygiene fixes across the pipeline."""

import json
import threading
from pathlib import Path

import pytest

from tabrec_agent import runtime
from tabrec_agent.schemas import InputPayload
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


class _SpyCheckpointer:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class _ExplodingAgent:
    """Stands in for a run that dies inside the graph."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def initial_state(self, payload):
        return {"input": payload}

    def stream(self, payload, thread_id):
        raise RuntimeError("sandbox died")
        yield  # pragma: no cover - makes this a generator


def test_a_failed_run_does_not_leak_its_checkpoint(monkeypatch):
    """The exception path used to re-raise without any cleanup.

    A failed run was never deleted from the checkpointer and — because it is not
    an interrupt — never registered in PENDING_STARTED_AT either, so the TTL
    sweep could not reach it. Every backend error leaked one whole AgentState.
    """
    spy = _SpyCheckpointer()
    monkeypatch.setattr(runtime, "GRAPH_CHECKPOINTER", spy)
    monkeypatch.setattr(runtime, "MainAgent", _ExplodingAgent)
    runtime.PENDING_STARTED_AT.clear()

    payload = InputPayload(index_name="mock", user_query="随便问一句")
    with pytest.raises(RuntimeError, match="sandbox died"):
        runtime.execute_agent(payload)

    assert spy.deleted, "the dead run's checkpoint was never released"
    assert not runtime.PENDING_STARTED_AT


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


def test_rule_review_fires_without_a_query_spec():
    """The Pro engine never builds a QuerySpec, so every operation-gated
    deterministic check used to pass silently on that path."""
    from tabrec_agent.nodes.output_review import _rule_review
    from tabrec_agent.schemas import (
        CellCitation,
        ComputeResult,
        FinalAnswer,
        InputPayload,
        MainAgentConfig,
        RetrievalHit,
        TaskRoute,
    )

    state = {
        "input": InputPayload(user_query="哪个城市投资最高？"),
        "config": MainAgentConfig(),
        "retrieval_hits": [RetrievalHit(table_id="t", score=1.0, reason="r")],
        "final_answer": FinalAnswer(answer="找到 12 条符合条件的记录。", confidence=0.9),
        "compute_result": ComputeResult(
            success=True, cited_cells=[CellCitation(table_id="t", row=1)]
        ),
        "tool_observations": [],
        "retrieved_tables": [],
        "task_route": TaskRoute(operation="lookup"),
    }

    issues, target = _rule_review(state)

    assert issues == ["Lookup 只返回了记录数量，没有回答用户询问的字段。"]
    assert target == "plan"


def test_tool_preview_bounds_rows_but_never_columns():
    from tabrec_agent.langchain_baseline import ExcelToolSession
    from tabrec_agent.schemas import MainAgentConfig, TableIR

    table = TableIR(
        table_id="t",
        workbook_id="/tmp/w.xlsx",
        sheet_id="s",
        sheet_name="s",
        cell_range="A1:Z99",
        columns=[f"c{i}" for i in range(60)],
        rows=[{f"c{i}": i for i in range(60)} for _ in range(50)],
    )
    session = ExcelToolSession(
        [table], config=MainAgentConfig(tool_preview_max_rows=5)
    )

    result = session.inspect_table("table_0", limit=100)

    # Rows are the size lever: tool output is re-sent on every later step.
    assert result["returned_rows"] == 5
    # Columns are not. A partly visible header is what makes an agent plan on
    # names that do not mean what it thinks.
    assert len(result["rows"][0]) == 60
    assert result["columns"] == table.columns


def test_no_column_list_reaching_the_planner_is_truncated():
    """README: "TableCard.columns 和 TableIR.columns 是完整列名".

    Several call sites sliced these to [:24], so on a wide sheet the planner
    could not see columns 25+ at all — 2.9% of benchmark target tables are
    wider than that, the widest at 373 columns.
    """
    from tabrec_agent.integrations.mimo_rag import _card_from_chunk
    from tabrec_agent.schemas import TableIR

    columns = [f"c{i}" for i in range(60)]
    table = TableIR(
        table_id="t",
        workbook_id="/tmp/w.xlsx",
        sheet_id="s",
        sheet_name="s",
        cell_range="A1:BH2",
        columns=columns,
        rows=[{c: 1 for c in columns}],
    )

    card = _card_from_chunk(table, {"text": "x"}, 0.9)

    assert card.columns == columns


def _lookup_state(answer: str, rows: list[dict]) -> dict:
    from tabrec_agent.schemas import (
        CellCitation,
        ComputeResult,
        FinalAnswer,
        InputPayload,
        MainAgentConfig,
        RetrievalHit,
        TaskRoute,
        ToolObservation,
    )

    return {
        "input": InputPayload(user_query="稻壳15在7月的收入是多少？"),
        "config": MainAgentConfig(),
        "retrieval_hits": [RetrievalHit(table_id="t", score=1.0, reason="r")],
        "final_answer": FinalAnswer(answer=answer, confidence=0.9),
        "compute_result": ComputeResult(
            success=True, cited_cells=[CellCitation(table_id="t", row=1)]
        ),
        "task_route": TaskRoute(operation="lookup"),
        "retrieved_tables": [],
        "tool_observations": [
            ToolObservation(
                tool_name="run_pandas_sandbox",
                success=True,
                message="ok",
                data={"success": True, "result_rows": rows},
            )
        ],
    }


def test_a_lookup_number_absent_from_the_result_is_rejected():
    """The engine-agnostic half of a check that needed a QuerySpec, so it never
    ran on the Pro path at all."""
    from tabrec_agent.nodes.output_review import _rule_review

    issues, target = _rule_review(
        _lookup_state("收入为 -9999.5。", [{"收入": -1709.107143}])
    )

    assert "找不到对应值" in issues[0]
    assert target == "plan"


def test_a_reformatted_value_still_counts_as_grounded():
    from tabrec_agent.nodes.output_review import _rule_review

    issues, _ = _rule_review(
        _lookup_state("收入为 -1709.11。", [{"收入": -1709.107143}])
    )

    assert issues == []


def test_a_row_count_counts_as_grounded():
    from tabrec_agent.nodes.output_review import _rule_review

    issues, _ = _rule_review(_lookup_state("共 2 条记录。", [{"a": "x"}, {"a": "y"}]))

    assert issues == []


def test_a_partly_grounded_answer_is_left_alone():
    """Lenient by design: only a wholly unsupported answer is reported."""
    from tabrec_agent.nodes.output_review import _rule_review

    issues, _ = _rule_review(
        _lookup_state("2024 年为 120，同比增长 8%。", [{"投资": 120}])
    )

    assert issues == []


def test_all_empty_result_fields_are_caught_at_verify_time():
    from tabrec_agent.nodes.output_review import evidence_issues

    state = _lookup_state("上海", [{"_source_row": 3, "城市": None, "投资": ""}])

    assert evidence_issues(state) == [
        "执行结果的所有字段都是空值，无法作为答案依据。"
    ]
