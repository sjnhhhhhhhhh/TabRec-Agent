from __future__ import annotations

import pytest
from openpyxl import Workbook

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


def test_sandbox_only_controller_skips_query_spec(monkeypatch):
    table = TableIR(
        table_id="income:Sheet1",
        workbook_id="income.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["姓名", "收入"],
        rows=[{"姓名": "稻壳1", "收入": 500}],
    )
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner.planner_available",
        lambda config: True,
    )
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner.choose_sandbox_only_action",
        lambda *args, **kwargs: ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Calculate directly.",
            args={
                "table_indices": [0],
                "code": "result = df[['姓名', '收入']]\nevidence = result",
                "_task_contract": {
                    "original_question": "wrong placeholder",
                    "objective": "找出收入最高的人",
                    "grain": "姓名",
                    "metrics": ["收入"],
                    "output_shape": "scalar",
                },
            },
        ),
    )

    planned = plan_react_action(
        {
            "input": InputPayload(user_query="谁的收入最高？", index_name="benchmark"),
            "config": MainAgentConfig(execution_mode="sandbox_only"),
            "retrieved_tables": [table],
            "task_route": TaskRoute(operation="analyze"),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert planned["pending_action"].tool_name == "run_pandas_sandbox"
    assert "query_spec" not in planned
    assert planned["task_contract"].original_question == "谁的收入最高？"
    assert "_task_contract" not in planned["pending_action"].args


def test_pandas_sandbox_executes_without_query_spec_and_can_render_chart():
    table = TableIR(
        table_id="income:Sheet1",
        workbook_id="income.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["月份", "收入"],
        rows=[
            {"月份": "1月", "收入": 500},
            {"月份": "2月", "收入": 800},
        ],
    )
    state = {
        "input": InputPayload(user_query="画出每月收入", index_name="benchmark"),
        "config": MainAgentConfig(execution_mode="sandbox_only"),
        "retrieved_tables": [table],
        "task_route": TaskRoute(operation="visualize", needs_chart=True),
        "pending_action": ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Prepare chart data.",
            args={
                "table_indices": [0],
                "code": "result = df[['月份', '收入']]\nevidence = result",
            },
        ),
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    executed = execute_react_action(state)
    assert executed["compute_result"].success is True
    assert executed["tool_observations"][-1].data["result_rows"][1]["收入"] == 800

    charted = execute_react_action(
        {
            **state,
            **executed,
            "pending_action": ReActAction(
                tool_name="generate_chart",
                rationale="Render verified rows.",
                args={
                    "chart_type": "bar",
                    "x_column": "月份",
                    "y_column": "收入",
                    "title": "月度收入",
                },
            ),
            "react_step": 2,
        }
    )

    assert charted["compute_result"].success is True
    assert charted["tool_observations"][-1].tool_name == "generate_chart"
    assert charted["tool_observations"][-1].data["source"] == "pandas_sandbox"


def test_failed_sandbox_refinement_does_not_erase_last_valid_result():
    table = TableIR(
        table_id="income:Sheet1",
        workbook_id="income.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B2",
        columns=["姓名", "收入"],
        rows=[{"姓名": "稻壳1", "收入": 500}],
    )
    state = {
        "input": InputPayload(user_query="收入是多少？", index_name="benchmark"),
        "config": MainAgentConfig(execution_mode="sandbox_only"),
        "retrieved_tables": [table],
        "pending_action": ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Read the value.",
            args={"code": "result = df\nevidence = result"},
        ),
        "tool_observations": [],
        "sandbox_attempts": [],
        "route_history": [],
        "react_step": 1,
    }
    successful = execute_react_action(state)

    failed = execute_react_action(
        {
            **state,
            **successful,
            "pending_action": ReActAction(
                tool_name="run_pandas_sandbox",
                rationale="Attempt a refinement.",
                args={"code": "import os\nresult = df"},
            ),
            "react_step": 2,
        }
    )

    assert failed["compute_result"].success is True
    assert failed["compute_result"].value == successful["compute_result"].value
    assert failed["sandbox_attempts"][-1]["success"] is False


def test_sandbox_only_exposes_complete_raw_sheet_without_header_parsing(tmp_path):
    workbook_path = tmp_path / "complex.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append(["日期", "收入"])
    sheet.append(["2020-01-01", 3128])
    sheet.append(["2020-01-02", 2198])
    workbook.save(workbook_path)

    table = TableIR(
        table_id="complex:Sheet1",
        workbook_id=str(workbook_path),
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        # Simulate a broken parser that consumed the first data row as headers.
        columns=["日期 > 2020-01-01", "收入 > 3128"],
        rows=[{"日期 > 2020-01-01": "2020-01-02", "收入 > 3128": 2198}],
        metadata={"resolved_path": str(workbook_path)},
    )
    state = {
        "input": InputPayload(user_query="列出每日收入", index_name="benchmark"),
        "config": MainAgentConfig(execution_mode="sandbox_only"),
        "retrieved_tables": [table],
        "pending_action": ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Use the complete raw sheet.",
            args={
                "table_indices": [0],
                "code": (
                    "raw = tables['raw_sheet_0']\n"
                    "result = raw[raw['_excel_row'] >= 2][['A', 'B', "
                    "'_source_table_id', '_source_row']]\n"
                    "evidence = result"
                ),
            },
        ),
        "tool_observations": [],
        "sandbox_attempts": [],
        "route_history": [],
        "react_step": 1,
    }

    executed = execute_react_action(state)

    rows = executed["tool_observations"][-1].data["result_rows"]
    assert rows[0]["A"] == "2020-01-01"
    assert rows[0]["B"] == 3128
    assert executed["tool_observations"][-1].data["evidence_fallback"] is False
    assert executed["sandbox_attempts"][-1]["raw_sheets"][0]["source_rows"] == 3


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


def test_visualization_uses_columns_derived_by_pandas_sandbox():
    table = TableIR(
        table_id="profit:Sheet1",
        workbook_id="profit.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["原月份", "原营业利润"],
        rows=[
            {"原月份": 1, "原营业利润": 100, "_source_row": 2},
            {"原月份": 2, "原营业利润": 300, "_source_row": 3},
        ],
    )
    spec = QuerySpec(
        operation="visualize",
        target_table_index=0,
        execution_strategy="pandas_sandbox",
        x_column="2022",
        y_column="营业利润及比例分析",
        chart_type="pie",
        chart_title="2022年上半年每月营业利润占比",
        pandas_code="""
result = pd.DataFrame({
    "月份": df["原月份"],
    "营业利润": df["原营业利润"],
    "占比(%)": df["原营业利润"] / df["原营业利润"].sum() * 100,
})
evidence = df
""",
        confidence=0.9,
    )
    state = {
        "input": InputPayload(
            user_query="帮我画一下2022年上半年每月营业利润占比的饼图。"
        ),
        "config": MainAgentConfig(planner_provider="rule"),
        "retrieved_tables": [table],
        "query_spec": spec,
        "pending_action": ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="test",
        ),
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    executed = execute_react_action(state)
    chart = executed["tool_observations"][-1]

    assert chart.tool_name == "generate_chart"
    assert chart.success is True
    assert chart.data["source"] == "pandas_sandbox"
    assert chart.data["x_column"] == "月份"
    assert chart.data["y_column"] == "占比(%)"
    assert chart.data["x_axis_label"] == "月份"
    assert chart.data["y_axis_label"] == "占比(%)"
    assert len(chart.data["rows"]) == 2


def test_visualization_replaces_generic_sandbox_columns_with_business_labels():
    table = TableIR(
        table_id="profit:Sheet1",
        workbook_id="profit.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["month", "profit"],
        rows=[
            {"month": 1, "profit": 100, "_source_row": 2},
            {"month": 2, "profit": 300, "_source_row": 3},
        ],
    )
    spec = QuerySpec(
        operation="visualize",
        target_table_index=0,
        execution_strategy="pandas_sandbox",
        chart_type="pie",
        chart_title="2022年上半年每月营业利润占比",
        pandas_code="""
result = pd.DataFrame({
    "labels": df["month"],
    "values": df["profit"] / df["profit"].sum() * 100,
})
evidence = df
""",
    )
    executed = execute_react_action(
        {
            "input": InputPayload(
                user_query="帮我画一下2022年上半年每月营业利润占比的饼图。"
            ),
            "config": MainAgentConfig(planner_provider="rule"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="run_pandas_sandbox",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )
    chart = executed["tool_observations"][-1]

    assert chart.tool_name == "generate_chart"
    assert chart.data["x_column"] == "月份"
    assert chart.data["y_column"] == "营业利润占比(%)"
    assert chart.data["x_axis_label"] == "月份"
    assert chart.data["y_axis_label"] == "营业利润占比(%)"
    assert chart.data["rows"][0]["月份"] == 1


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


def test_main_controller_forces_sandbox_after_structured_chart_failure(monkeypatch):
    import tabrec_agent.integrations.qwen_planner as qwen_planner

    responses = iter(
        [
            '{"tool_name":"generate_chart","rationale":"retry","args":{}}',
            (
                '{"tool_name":"run_pandas_sandbox","rationale":"rebuild",'
                '"args":{"table_indices":[0],"code":"result = '
                'tables[\\"raw_region_0\\"].head(2)\\nevidence = result"}}'
            ),
        ]
    )
    purposes = []

    def fake_chat(_messages, _config, *, purpose):
        purposes.append(purpose)
        return next(responses)

    monkeypatch.setattr(qwen_planner, "chat_with_qwen", fake_chat)
    table = TableIR(
        table_id="profit",
        workbook_id="profit.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["2022", "营业利润及比例分析"],
        rows=[{"2022": 1, "营业利润及比例分析": 100}],
    )
    action = qwen_planner.choose_main_agent_action(
        "画出2022年每月营业利润占比饼图",
        QuerySpec(operation="visualize", chart_type="pie"),
        [table],
        [
            ToolObservation(
                tool_name="inspect_region",
                success=True,
                message="inspected",
                data={
                    "table_index": 0,
                    "sandbox_views": {
                        "wide": "raw_region_0",
                        "long": "raw_cells_0",
                    },
                },
            ),
            ToolObservation(
                tool_name="generate_chart",
                success=False,
                message="invalid axes",
                data={},
            ),
        ],
        MainAgentConfig(),
    )

    assert action.tool_name == "run_pandas_sandbox"
    assert action.args["code"]
    assert purposes == ["main_react_action", "main_react_chart_fallback"]
