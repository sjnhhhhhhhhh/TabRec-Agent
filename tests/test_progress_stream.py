from backend import _execute_agent, _node_progress_event
from tabrec_agent.main_agent import MainAgent
from tabrec_agent.schemas import (
    InputPayload,
    IterativeTaskPlan,
    ReActAction,
    RetrievalHit,
    TableIR,
    TaskPlanStep,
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

    # The stream must expose real graph nodes in order. Assert the backbone
    # rather than every node, so bookkeeping nodes can be added without churn.
    backbone = [
        "prepare_run",
        "retrieve_tables",
        "route_intent",
        "build_rag_context",
        "plan_react_action",
        "execute_react_action",
        "verify",
        "synthesize",
        "review_output",
    ]
    positions = [nodes.index(node) for node in backbone]
    assert positions == sorted(positions)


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


def test_pro_plan_progress_event_carries_live_step_status():
    plan = IterativeTaskPlan(
        goal="比较投资并画图",
        steps=[
            TaskPlanStep(
                step_id="inspect",
                description="确认字段",
                status="completed",
            ),
            TaskPlanStep(
                step_id="chart",
                description="生成图表",
                status="in_progress",
            ),
        ],
    )

    event = _node_progress_event(
        "run_pro_plan_stage",
        {"task_plan": plan},
        {},
        elapsed_ms=4200,
    )

    assert event["node"] == "run_pro_plan_stage"
    assert event["index"] == 2
    assert event["task_plan"]["steps"][1]["status"] == "in_progress"
    assert "生成图表" in event["detail"]
