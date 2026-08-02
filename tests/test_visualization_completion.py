from tabrec_agent.graph import route_after_react_action
from tabrec_agent.nodes.react_loop import plan_react_action
from tabrec_agent.nodes.verify import verify
from tabrec_agent.schemas import (
    CellCitation,
    ComputeResult,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    TableIR,
    TaskRoute,
    ToolObservation,
)


def _table() -> TableIR:
    return TableIR(
        table_id="sales",
        workbook_id="sales.xlsx",
        sheet_id="data",
        sheet_name="data",
        cell_range="A1:B3",
        columns=["month", "revenue"],
        rows=[
            {"month": "Jan", "revenue": 100, "_source_row": 2},
            {"month": "Feb", "revenue": 200, "_source_row": 3},
        ],
    )


def _state(observations: list[ToolObservation]) -> dict:
    return {
        "input": InputPayload(user_query="Draw a monthly revenue chart."),
        "config": MainAgentConfig(planner_provider="rule"),
        "retrieved_tables": [_table()],
        "task_route": TaskRoute(
            operation="visualize",
            needs_chart=True,
            needs_calculation=True,
        ),
        "query_spec": QuerySpec(
            operation="visualize",
            x_column="month",
            y_column="revenue",
            chart_type="bar",
        ),
        "pending_action": ReActAction(
            tool_name="run_calculation",
            rationale="prepare chart data",
        ),
        "compute_result": ComputeResult(
            value=300,
            success=True,
            cited_cells=[
                CellCitation(table_id="sales", row=2, column="revenue", value=100)
            ],
        ),
        "tool_observations": observations,
        "route_history": [],
        "react_step": 1,
    }


def _calculation_observation() -> ToolObservation:
    return ToolObservation(
        tool_name="run_calculation",
        success=True,
        message="calculated",
        data={"result_rows": [{"month": "Jan", "revenue": 100}]},
    )


def _chart_observation() -> ToolObservation:
    return ToolObservation(
        tool_name="generate_chart",
        success=True,
        message="chart",
        data={
            "chart_type": "bar",
            "x_column": "month",
            "y_column": "revenue",
            "x_axis_label": "month",
            "y_axis_label": "revenue",
            "title": "Monthly revenue",
            "rows": [
                {"month": "Jan", "revenue": 100},
                {"month": "Feb", "revenue": 200},
            ],
        },
    )


def test_visualization_cannot_finish_with_only_computed_data():
    state = _state([_calculation_observation()])

    assert route_after_react_action(state) == "continue"
    assert verify(state)["verification"].passed is False
    assert verify(state)["verification"].retry_target == "react_loop"


def test_visualization_plans_chart_after_computation():
    state = _state([_calculation_observation()])

    planned = plan_react_action(state)

    assert planned["pending_action"].tool_name == "generate_chart"


def test_visualization_finishes_only_with_renderable_chart():
    state = _state([_calculation_observation(), _chart_observation()])

    assert route_after_react_action(state) == "verify"
    assert verify(state)["verification"].passed is True
