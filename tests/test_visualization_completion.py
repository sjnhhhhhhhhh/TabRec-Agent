from tabrec_agent.graph import route_after_react_action
from tabrec_agent.nodes.react_loop import execute_react_action, plan_react_action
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


def test_grouped_count_chart_counts_rows_instead_of_summing_a_metric():
    table = TableIR(
        table_id="buildings",
        workbook_id="buildings.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C4",
        columns=["省份", "项目名称", "建筑高度"],
        rows=[
            {"省份": "上海", "项目名称": "A", "建筑高度": 600, "_source_row": 2},
            {"省份": "上海", "项目名称": "B", "建筑高度": 500, "_source_row": 3},
            {"省份": "江苏", "项目名称": "C", "建筑高度": 400, "_source_row": 4},
        ],
    )
    executed = execute_react_action(
        {
            "input": InputPayload(user_query="各省份有多少栋建筑？画柱状图"),
            "config": MainAgentConfig(planner_provider="rule"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(
                operation="visualize",
                target_table_index=0,
                x_column="省份",
                group_by="省份",
                aggregation="count",
                chart_type="bar",
                chart_title="各省份建筑数量",
                x_axis_label="省份",
                y_axis_label="数量（栋）",
            ),
            "pending_action": ReActAction(
                tool_name="generate_chart",
                rationale="Count buildings by province.",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    chart = executed["tool_observations"][-1]
    assert chart.success is True
    assert chart.data["aggregation"] == "count"
    assert chart.data["y_column"] == "count"
    assert chart.data["rows"] == [
        {"省份": "上海", "count": 2},
        {"省份": "江苏", "count": 1},
    ]


def test_missing_province_dimension_fails_fast_without_exploration():
    table = TableIR(
        table_id="buildings",
        workbook_id="buildings.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B2",
        columns=["项目名称", "建筑高度"],
        rows=[{"项目名称": "上海中心", "建筑高度": 632}],
    )
    planned = plan_react_action(
        {
            "input": InputPayload(user_query="各省份有多少栋建筑？画柱状图"),
            "config": MainAgentConfig(planner_provider="rule"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(
                operation="visualize",
                validation_checks={"province_dimension_available": False},
                validation_issues=["源表没有省份字段。"],
            ),
            "task_route": TaskRoute(operation="visualize", needs_chart=True),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert planned["pending_action"].tool_name == "ask_clarification"
    assert "没有可验证的“省份”字段" in planned["pending_action"].args["question"]
