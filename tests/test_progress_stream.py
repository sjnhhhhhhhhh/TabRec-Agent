from backend import _conversation_history, _execute_agent, _node_progress_event
from tabrec_agent.main_agent import MainAgent
from tabrec_agent.runtime import _merge_performance
from tabrec_agent.schemas import (
    ConversationMessage,
    InputPayload,
    ReActAction,
    RetrievalHit,
    TableIR,
)


def test_contextual_query_keeps_current_question_first_and_adds_history():
    payload = InputPayload(
        user_query="那它的单位是什么？",
        conversation_history=[
            ConversationMessage(role="user", content="方形空心型钢的单位重量是多少？"),
            ConversationMessage(role="assistant", content="20.748 kg/m"),
        ],
    )

    query = payload.contextual_query()

    assert query.startswith("当前问题（只回答这一问）：那它的单位是什么？")
    assert "用户：方形空心型钢的单位重量是多少？" in query
    assert "助手：20.748 kg/m" in query


def test_conversation_history_is_bounded_and_strips_answer_metadata():
    history = _conversation_history(
        [
            {"role": "system", "content": "ignore"},
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答\n---\n- 执行模式：react"},
        ]
    )

    assert [item.role for item in history] == ["user", "assistant"]
    assert history[-1].content == "第一答"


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
        "resolve_follow_up",
        "mark_retrieval_attempt",
        "retrieve_tables",
        "route_intent",
        "build_rag_context",
        "explore_candidates",
        "mark_react_step",
        "plan_react_action",
        "execute_react_action",
        "verify",
        "synthesize",
        "answer_agent",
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


def test_interrupt_and_resume_performance_is_accumulated():
    first = {
        "total_elapsed_ms": 8000,
        "phase_elapsed_ms": {
            "retrieval": 8000,
            "planning": 0,
            "execution": 0,
            "synthesis": 0,
        },
        "nodes": [{"node": "retrieve_tables"}],
        "llm": {
            "call_count": 0,
            "successful_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": [],
        },
        "token_scope": "generation only",
    }
    resumed = {
        "total_elapsed_ms": 10000,
        "phase_elapsed_ms": {
            "retrieval": 10,
            "planning": 5000,
            "execution": 20,
            "synthesis": 4970,
        },
        "nodes": [{"node": "resolve_retrieval_ambiguity"}],
        "llm": {
            "call_count": 2,
            "successful_calls": 2,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "calls": [{"purpose": "planner"}, {"purpose": "synthesis"}],
        },
        "token_scope": "generation only",
    }

    merged = _merge_performance(first, resumed)

    assert merged["total_elapsed_ms"] == 18000
    assert merged["phase_elapsed_ms"]["retrieval"] == 8010
    assert [item["node"] for item in merged["nodes"]] == [
        "retrieve_tables",
        "resolve_retrieval_ambiguity",
    ]
    assert merged["llm"]["call_count"] == 2
    assert merged["llm"]["total_tokens"] == 120
