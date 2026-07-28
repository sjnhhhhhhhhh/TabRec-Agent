from backend import _execute_agent, _node_progress_event
from tabrec_agent.main_agent import MainAgent
from tabrec_agent.schemas import (
    InputPayload,
    ReActAction,
    RetrievalHit,
    TableIR,
)


def test_main_agent_stream_exposes_real_langgraph_nodes():
    events = list(
        MainAgent().stream(
            InputPayload(
                user_query="sum revenue",
                index_name="mock_excel_index",
            )
        )
    )
    nodes = [next(iter(event)) for event in events]

    assert nodes == [
        "prepare_run",
        "mark_retrieval_attempt",
        "retrieve_tables",
        "route_intent",
        "build_rag_context",
        "mark_react_step",
        "plan_react_action",
        "execute_react_action",
        "verify",
        "synthesize",
        "mark_review_step",
        "review_output",
    ]


def test_progress_events_map_planning_and_execution_to_different_stages():
    table = TableIR(
        table_id="revenue",
        workbook_id="mock.xlsx",
        sheet_id="Revenue",
        sheet_name="Revenue",
        cell_range="A1:B3",
        columns=["year", "revenue"],
        rows=[{"year": 2024, "revenue": 130}],
    )
    retrieval = _node_progress_event(
        "retrieve_tables",
        {
            "retrieval_hits": [RetrievalHit(table_id="revenue", score=0.9)],
            "retrieved_tables": [table],
        },
        {},
        elapsed_ms=1200,
    )
    planned = _node_progress_event(
        "plan_react_action",
        {
            "pending_action": ReActAction(
                tool_name="run_calculation",
                rationale="calculate",
            )
        },
        {},
        elapsed_ms=3500,
    )

    assert retrieval["index"] == 1
    assert retrieval["node"] == "retrieve_tables"
    assert planned["index"] == 2
    assert "run_calculation" in planned["detail"]


def test_agent_execution_reports_phase_timings():
    _state, performance = _execute_agent(
        InputPayload(
            user_query="sum revenue",
            index_name="mock_excel_index",
        )
    )

    assert performance["total_elapsed_ms"] >= 0
    assert set(performance["phase_elapsed_ms"]) == {
        "retrieval",
        "planning",
        "execution",
        "synthesis",
    }
    assert performance["nodes"]
    assert performance["llm"]["call_count"] == 0
