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
    ToolObservation,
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


def test_pandas_sandbox_exposes_spreadsheet_number_coercion_helpers():
    output = run_pandas_code(
        """
values = to_numeric_series(df["金额"])
result = {"最大金额": values.max()}
""",
        {
            "table_0": [
                {"金额": "¥28,968.00"},
                {"金额": "¥51.198.00"},
                {"金额": "¥507,400.00"},
            ]
        },
    )

    assert output.success is True
    assert output.result_rows == [{"最大金额": 507400.0}]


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


def test_invalid_sandbox_plan_enters_main_agent_controller(monkeypatch):
    import tabrec_agent.integrations.qwen_planner as qwen_planner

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
    monkeypatch.setattr(qwen_planner, "planner_available", lambda _config: True)
    monkeypatch.setattr(
        qwen_planner,
        "choose_main_agent_action",
        lambda *_args, **_kwargs: ReActAction(
            tool_name="inspect_region",
            rationale="Inspect source cells before replacing the invalid code.",
            args={"table_index": 0},
        ),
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

    assert planned["pending_action"].tool_name == "inspect_region"


def test_action_code_can_query_an_inspected_raw_workbook_region():
    table = TableIR(
        table_id="income:Sheet1",
        workbook_id="income.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A12:B14",
        columns=["明细", "值"],
        rows=[{"明细": "模板", "值": None}],
        metadata={"data_start_row": 12},
    )
    spec = QuerySpec(
        operation="compare",
        target_table_index=0,
        target_table_indices=[0],
        filter_conditions=[
            {"column": "明细", "operator": "==", "value": "不存在"}
        ],
        execution_strategy="pandas_sandbox",
        pandas_code="result = df.head(0)",
        confidence=0.2,
    )
    inspected = ToolObservation(
        tool_name="inspect_region",
        success=True,
        message="Inspected E6:G7.",
        data={
            "table_index": 0,
            "source": "workbook",
            "sheet": "Sheet1",
            "range": "E6:G7",
            "sandbox_views": {
                "wide": "raw_region_0",
                "long": "raw_cells_0",
            },
            "rows": [
                {
                    "row": 6,
                    "cells": [
                        {"coordinate": "E6", "value": "测试总数"},
                        {"coordinate": "F6", "value": "已登记"},
                    ],
                },
                {
                    "row": 7,
                    "cells": [
                        {"coordinate": "E7", "value": 55},
                        {"coordinate": "F7", "value": 6},
                    ],
                },
            ],
        },
    )
    state = {
        "input": InputPayload(user_query="未登记测试有多少？"),
        "config": MainAgentConfig(planner_provider="rule"),
        "retrieved_tables": [table],
        "query_spec": spec,
        "task_route": TaskRoute(operation="compare"),
        "tool_observations": [inspected],
        "route_history": [],
        "react_step": 2,
        "pending_action": ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Use the inspected KPI cells.",
            args={
                "table_indices": [0],
                "code": """
raw = tables["raw_region_0"]
total = pd.to_numeric(raw.loc[raw["_excel_row"] == 7, "E"]).iloc[0]
registered = pd.to_numeric(raw.loc[raw["_excel_row"] == 7, "F"]).iloc[0]
result = {"未登记测试数": int(total - registered)}
evidence = raw.loc[raw["_excel_row"] == 7]
""",
            },
        ),
    }

    executed = execute_react_action(state)

    observation = executed["tool_observations"][-1]
    assert observation.success is True
    assert observation.data["result_rows"] == [{"未登记测试数": 49}]
    assert observation.data["code_source"] == "action"
    assert observation.data["raw_regions_used"][0]["wide"] == "raw_region_0"
