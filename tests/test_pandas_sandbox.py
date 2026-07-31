from __future__ import annotations

import pytest

from tabrec_agent.nodes.react_loop import execute_react_action, plan_react_action
from tabrec_agent.plan_validation import assess_query_spec
from tabrec_agent.pandas_sandbox import (
    SandboxValidationError,
    run_pandas_code,
    validate_pandas_code,
)
from tabrec_agent.schemas import (
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    TableIR,
    TaskRoute,
)


def test_pandas_sandbox_supports_melt_and_preserves_lineage():
    code = """
long = df.melt(
    id_vars=["姓名", "_source_table_id", "_source_row"],
    value_vars=["1月", "2月"],
    var_name="月份",
    value_name="收入",
)
result = long.sort_values("收入", ascending=False).head(1)
evidence = result
"""
    output = run_pandas_code(
        code,
        {
            "table_0": [
                {
                    "姓名": "稻壳1",
                    "1月": 500,
                    "2月": 200,
                    "_source_table_id": "income:Sheet1",
                    "_source_row": 2,
                },
                {
                    "姓名": "稻壳2",
                    "1月": 1500,
                    "2月": 260,
                    "_source_table_id": "income:Sheet1",
                    "_source_row": 3,
                },
            ]
        },
        timeout_seconds=5,
    )

    assert output.success is True
    assert output.result_rows[0]["姓名"] == "稻壳2"
    assert output.result_rows[0]["月份"] == "1月"
    assert output.result_rows[0]["收入"] == 1500
    assert output.evidence_rows[0]["_source_row"] == 3


def test_pandas_sandbox_exposes_read_only_table_id_alias():
    output = run_pandas_code(
        "result = tables['income:Sheet1'].head(1)",
        {"table_0": [{"姓名": "稻壳1", "收入": 500}]},
        aliases={"income:Sheet1": "table_0"},
    )

    assert output.success is True
    assert output.result_rows == [{"姓名": "稻壳1", "收入": 500}]


@pytest.mark.parametrize(
    "code",
    [
        "import os\nresult = 1",
        "result = pd.read_excel('secret.xlsx')",
        "result = pd.io.common.os.system('echo unsafe')",
        "result = df.query('value > 0')",
        "open('secret.txt')\nresult = 1",
    ],
)
def test_pandas_sandbox_rejects_io_and_dynamic_execution(code):
    with pytest.raises(SandboxValidationError):
        validate_pandas_code(code)


def test_main_agent_routes_complex_plan_to_sandbox_and_returns_evidence():
    table = TableIR(
        table_id="income:Sheet1",
        workbook_id="income.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C3",
        columns=["姓名", "1月", "2月"],
        rows=[
            {"姓名": "稻壳1", "1月": 500, "2月": 200, "_source_row": 2},
            {"姓名": "稻壳2", "1月": 1500, "2月": 260, "_source_row": 3},
        ],
        metadata={"data_start_row": 2},
    )
    spec = QuerySpec(
        operation="compare",
        target_table_index=0,
        target_table_indices=[0],
        execution_strategy="pandas_sandbox",
        pandas_code="""
long = df.melt(
    id_vars=["姓名", "_source_table_id", "_source_row"],
    value_vars=["1月", "2月"],
    var_name="月份",
    value_name="收入",
)
result = long.sort_values("收入", ascending=False).head(1)
evidence = result
""",
        confidence=0.9,
    )
    state = {
        "input": InputPayload(user_query="任意人员任意月份的最高收入是多少？"),
        "config": MainAgentConfig(planner_provider="rule"),
        "retrieved_tables": [table],
        "query_spec": spec,
        "task_route": TaskRoute(operation="compare"),
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    planned = plan_react_action(state)
    assert planned["pending_action"].tool_name == "run_pandas_sandbox"

    executed = execute_react_action(
        {
            **state,
            "pending_action": ReActAction(
                tool_name="run_pandas_sandbox",
                rationale="test",
            ),
        }
    )
    observation = executed["tool_observations"][-1]
    assert observation.success is True
    assert observation.data["result_rows"][0]["姓名"] == "稻壳2"
    assert executed["compute_result"].cited_cells[0].row == 3


def test_invalid_sandbox_plan_replans_before_spreadsheet_exploration():
    table = TableIR(
        table_id="projects",
        workbook_id="projects.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["项目名称", "数量"],
        rows=[{"项目名称": "运输机器人", "数量": "230套"}],
    )
    invalid = assess_query_spec(
        "哪个项目的数量最多？",
        QuerySpec(
            operation="compare",
            execution_strategy="pandas_sandbox",
            pandas_code="import re\nresult = df.head(1)",
            confidence=0.98,
        ),
        [table],
    )
    state = {
        "input": InputPayload(user_query="哪个项目的数量最多？"),
        "config": MainAgentConfig(planner_provider="auto"),
        "retrieved_tables": [table],
        "query_spec": invalid,
        "task_route": TaskRoute(operation="compare"),
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    planned = plan_react_action(state)

    assert planned["pending_action"].tool_name == "replan"
    assert "inspect_region" not in planned["route_history"]
