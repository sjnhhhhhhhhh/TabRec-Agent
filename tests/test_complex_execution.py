from pathlib import Path
from datetime import datetime

from openpyxl import Workbook

from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter
from tabrec_agent.integrations.qwen_planner import plan_query
from tabrec_agent.nodes.react_loop import execute_react_action, plan_react_action
from tabrec_agent.schemas import (
    ArtifactReview,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    TableIR,
)


def _table(table_id: str, rows: list[dict], columns: list[str]) -> TableIR:
    return TableIR(
        table_id=table_id,
        workbook_id=f"{table_id}.xlsx",
        sheet_id="data",
        sheet_name="data",
        cell_range="A1:D20",
        title=table_id,
        columns=columns,
        rows=rows,
    )


def test_plan_repair_routes_to_one_explicit_replan():
    table = _table("sales", [{"产品": "A"}], ["产品"])
    result = plan_react_action(
        {
            "input": InputPayload(user_query="产品是什么？", index_name="benchmark"),
            "config": MainAgentConfig(planner_provider="rule"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(
                operation="lookup",
                value_column="产品",
                answer_columns=["产品"],
                confidence=0.9,
            ),
            "artifact_review": ArtifactReview(
                passed=False,
                reason="答案字段需要修复",
                issues=["答案字段需要修复"],
                repair_target="plan",
            ),
            "repair_feedback": "答案字段需要修复",
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    assert result["pending_action"].tool_name == "replan"


def test_group_filter_sort_and_top_k_are_executed_by_pandas():
    table = _table(
        "sales",
        [
            {"年份": 2020, "区域": "华北", "销售额": 10},
            {"年份": 2021, "区域": "华北", "销售额": 40},
            {"年份": 2021, "区域": "华东", "销售额": 80},
            {"年份": 2022, "区域": "华北", "销售额": 30},
            {"年份": 2022, "区域": "华东", "销售额": 20},
            {"年份": 2022, "区域": "华南", "销售额": 60},
        ],
        ["年份", "区域", "销售额"],
    )
    spec = QuerySpec(
        operation="calculate",
        target_table_index=0,
        value_column="销售额",
        group_by="区域",
        aggregation="sum",
        filter_conditions=[{"column": "年份", "operator": ">=", "value": 2021}],
        sort_by="销售额",
        sort_order="desc",
        limit=2,
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="2021年后各区域销售额前两名"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="run_calculation",
                rationale="test",
                args={"table_index": 0},
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    rows = result["tool_observations"][-1].data["result_rows"]
    assert [row["区域"] for row in rows] == ["华东", "华北"]
    assert [float(row["销售额"]) for row in rows] == [100.0, 70.0]
    assert result["compute_result"].success is True


def test_named_entity_percentage_growth_uses_reference_entity_as_baseline():
    table = _table(
        "sports",
        [
            {"班级名称": "x年级x班1", "班主任": "唐娜", "总积分": 29},
            {"班级名称": "x年级x班6", "班主任": "罗瑞", "总积分": 16},
        ],
        ["班级名称", "班主任", "总积分"],
    )
    spec = QuerySpec(
        operation="compare",
        target_table_index=0,
        x_column="班主任",
        value_column="总积分",
        aggregation="growth",
        baseline_period="罗瑞",
        target_period="唐娜",
        filter_conditions=[
            {
                "column": "班主任",
                "operator": "in",
                "value": ["唐娜", "罗瑞"],
                "match_mode": "exact_text",
            }
        ],
    )

    result = execute_react_action(
        {
            "input": InputPayload(user_query="今年运动会唐娜班比罗瑞班积分高百分之多少？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(tool_name="run_calculation", rationale="test"),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["compute_result"].success is True
    assert result["compute_result"].unit == "percent"
    assert result["compute_result"].value == 0.8125
    assert len(result["compute_result"].cited_cells) >= 2


def test_validated_named_entity_growth_executes_before_exploration(monkeypatch):
    import tabrec_agent.integrations.qwen_planner as qwen_planner

    target = _table(
        "sports",
        [
            {"班主任": "唐娜", "总积分": 29},
            {"班主任": "罗瑞", "总积分": 16},
        ],
        ["班主任", "总积分"],
    )
    noisy_candidate = _table("noisy", [{"column_1": "x"}], ["column_1"])
    noisy_candidate.metadata["parser_issues"] = ["ambiguous header"]
    spec = QuerySpec(
        operation="compare",
        target_table_index=0,
        target_table_indices=[0],
        x_column="班主任",
        value_column="总积分",
        aggregation="growth",
        baseline_period="罗瑞",
        target_period="唐娜",
        confidence=0.98,
        planner_confidence=0.98,
        structural_confidence=1.0,
        validation_checks={"referenced_columns_exist": True},
    )
    monkeypatch.setattr(qwen_planner, "planner_available", lambda _config: True)

    planned = plan_react_action(
        {
            "input": InputPayload(
                user_query="今年运动会唐娜班比罗瑞班积分高百分之多少？"
            ),
            "config": MainAgentConfig(
                planner_provider="auto",
                execution_mode="hybrid",
            ),
            "retrieved_tables": [target, noisy_candidate],
            "query_spec": spec,
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert planned["pending_action"].tool_name == "execute_table_plan"


def test_dataframe_plan_calculates_accuracy_and_error_rate_over_all_rows():
    table = _table(
        "evaluation",
        [
            {"用例": "A", "预期结果": "通过", "实际结果": "通过"},
            {"用例": "B", "预期结果": "失败", "实际结果": "失败"},
            {"用例": "C", "预期结果": "通过", "实际结果": "失败"},
            {"用例": "D", "预期结果": 1, "实际结果": "1.0"},
        ],
        ["用例", "预期结果", "实际结果"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "calculate",
            "target_table_indices": [0],
            "dataframe_steps": [
                {
                    "type": "derive",
                    "output_column": "是否正确",
                    "operator": "eq",
                    "left_column": "预期结果",
                    "right_column": "实际结果",
                },
                {
                    "type": "derive",
                    "output_column": "是否错误",
                    "operator": "ne",
                    "left_column": "预期结果",
                    "right_column": "实际结果",
                },
                {
                    "type": "aggregate",
                    "metrics": [
                        {"name": "总用例数", "operator": "count", "unit": "count"},
                        {
                            "name": "正确数",
                            "operator": "sum",
                            "column": "是否正确",
                            "unit": "count",
                        },
                        {
                            "name": "错误数",
                            "operator": "sum",
                            "column": "是否错误",
                            "unit": "count",
                        },
                        {
                            "name": "正确率",
                            "operator": "mean",
                            "column": "是否正确",
                            "unit": "percent",
                        },
                        {
                            "name": "错误率",
                            "operator": "mean",
                            "column": "是否错误",
                            "unit": "percent",
                        },
                    ],
                },
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="统计全部测试用例的正确率和错误率"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="run_calculation",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    observation = result["tool_observations"][-1]
    metrics = observation.data["result_rows"][0]
    assert metrics == {
        "总用例数": 4,
        "正确数": 3.0,
        "错误数": 1.0,
        "正确率": 0.75,
        "错误率": 0.25,
    }
    assert observation.data["rows_used"] == 4
    assert "正确率=75.00%" in result["compute_result"].value


def test_dataframe_plan_supports_grouped_accuracy():
    table = _table(
        "evaluation",
        [
            {"任务类型": "Lookup", "预期": "A", "实际": "A"},
            {"任务类型": "Lookup", "预期": "B", "实际": "C"},
            {"任务类型": "Reasoning", "预期": "10", "实际": 10},
            {"任务类型": "Reasoning", "预期": "20", "实际": 20.0},
        ],
        ["任务类型", "预期", "实际"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "calculate",
            "dataframe_steps": [
                {
                    "type": "derive",
                    "output_column": "is_correct",
                    "operator": "eq",
                    "left_column": "预期",
                    "right_column": "实际",
                },
                {
                    "type": "aggregate",
                    "group_by": ["任务类型"],
                    "metrics": [
                        {"name": "样本数", "operator": "count", "unit": "count"},
                        {
                            "name": "正确率",
                            "operator": "mean",
                            "column": "is_correct",
                            "unit": "percent",
                        },
                    ],
                },
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="按任务类型统计正确率"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(tool_name="run_calculation", rationale="test"),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["tool_observations"][-1].data["result_rows"] == [
        {"任务类型": "Lookup", "样本数": 2, "正确率": 0.5},
        {"任务类型": "Reasoning", "样本数": 2, "正确率": 1.0},
    ]


def test_dataframe_plan_unions_compatible_sheets_before_aggregation():
    january = _table(
        "january",
        [{"预期": "A", "实际": "A"}, {"预期": "B", "实际": "B"}],
        ["预期", "实际"],
    ).model_copy(update={"sheet_name": "1月"})
    february = _table(
        "february",
        [{"预期": "C", "实际": "X"}, {"预期": "D", "实际": "D"}],
        ["预期", "实际"],
    ).model_copy(update={"sheet_name": "2月"})
    spec = QuerySpec.model_validate(
        {
            "operation": "calculate",
            "target_table_indices": [0, 1],
            "combine_mode": "union",
            "dataframe_steps": [
                {
                    "type": "derive",
                    "output_column": "is_correct",
                    "operator": "eq",
                    "left_column": "预期",
                    "right_column": "实际",
                },
                {
                    "type": "aggregate",
                    "metrics": [
                        {"name": "总数", "operator": "count", "unit": "count"},
                        {
                            "name": "正确率",
                            "operator": "mean",
                            "column": "is_correct",
                            "unit": "percent",
                        },
                    ],
                },
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="统计所有月份的总体正确率"),
            "retrieved_tables": [january, february],
            "query_spec": spec,
            "pending_action": ReActAction(tool_name="run_calculation", rationale="test"),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    observation = result["tool_observations"][-1]
    assert observation.data["tables_used"] == 2
    assert observation.data["result_rows"] == [{"总数": 4, "正确率": 0.75}]


def test_cross_table_comparison_uses_the_same_metric_and_aggregation():
    left = _table("north", [{"销售额": 10}, {"销售额": 20}], ["销售额"])
    right = _table("south", [{"销售额": 15}, {"销售额": 25}], ["销售额"])
    spec = QuerySpec(
        operation="compare",
        target_table_index=0,
        target_table_indices=[0, 1],
        value_column="销售额",
        aggregation="sum",
        sort_order="desc",
        limit=2,
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="比较两个区域的销售额"),
            "retrieved_tables": [left, right],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    rows = result["tool_observations"][-1].data["result_rows"]
    assert [row["table"] for row in rows] == ["south", "north"]
    assert [row["value"] for row in rows] == [40.0, 30.0]


def test_compare_dataframe_plan_keeps_all_tied_extrema_rows():
    table = _table(
        "projects",
        [
            {"项目": "闸门", "工程量": 0.01},
            {"项目": "运输构件", "工程量": "0.010"},
            {"项目": "混凝土", "工程量": 8.5},
        ],
        ["项目", "工程量"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "dataframe_steps": [
                {
                    "type": "rank",
                    "by": "工程量",
                    "order": "asc",
                    "limit": 1,
                    "keep_ties": True,
                    "normalize": "number",
                },
                {
                    "type": "select",
                    "columns": ["项目", "工程量"],
                    "limit": 10,
                },
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="哪个项目的工程量最小？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["tool_observations"][-1].data["result_rows"] == [
        {"项目": "闸门", "工程量": 0.01},
        {"项目": "运输构件", "工程量": "0.010"},
    ]


def test_lookup_route_executes_dataframe_rank_plan_instead_of_ignoring_it():
    table = _table(
        "dates",
        [
            {"项目": "运输机器人", "预计结束日期": "2025-01-02"},
            {"项目": "接待机器人", "预计结束日期": "2025-03-10"},
        ],
        ["项目", "预计结束日期"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "lookup",
            "answer_columns": ["项目", "预计结束日期"],
            "dataframe_steps": [
                {
                    "type": "rank",
                    "by": "预计结束日期",
                    "order": "desc",
                    "limit": 1,
                    "normalize": "date",
                },
                {"type": "select", "columns": ["项目", "预计结束日期"]},
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="哪个项目预计结束最晚？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["tool_observations"][-1].data["result_rows"] == [
        {"项目": "接待机器人", "预计结束日期": "2025-03-10"}
    ]


def test_compare_dataframe_plan_filters_named_candidates_then_ranks():
    table = _table(
        "products",
        [
            {"产品": "电脑", "市场价": 1548},
            {"产品": "洗衣机", "市场价": 2005},
            {"产品": "冰箱", "市场价": 9000},
        ],
        ["产品", "市场价"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "dataframe_steps": [
                {
                    "type": "filter",
                    "column": "产品",
                    "operator": "in",
                    "value": ["电脑", "洗衣机"],
                    "normalize": "text",
                },
                {
                    "type": "rank",
                    "by": "市场价",
                    "order": "desc",
                    "limit": 1,
                    "keep_ties": True,
                    "normalize": "number",
                },
                {"type": "select", "columns": ["产品", "市场价"]},
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="电脑和洗衣机哪个市场价更高？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["tool_observations"][-1].data["result_rows"] == [
        {"产品": "洗衣机", "市场价": 2005}
    ]
    assert len(result["tool_observations"][-1].data["evidence_rows"]) == 2


def test_compare_dataframe_plan_filters_rows_by_two_column_comparison():
    table = _table(
        "payments",
        [
            {"项目": "Project 1", "确认付款": 90, "结算金额": 100},
            {"项目": "Project 2", "确认付款": 120, "结算金额": 100},
            {"项目": "Project 3", "确认付款": "80", "结算金额": 100},
        ],
        ["项目", "确认付款", "结算金额"],
    )
    spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "dataframe_steps": [
                {
                    "type": "derive",
                    "output_column": "付款低于结算",
                    "operator": "lt",
                    "left_column": "确认付款",
                    "right_column": "结算金额",
                    "normalize": "number",
                },
                {
                    "type": "filter",
                    "column": "付款低于结算",
                    "operator": "truthy",
                },
                {
                    "type": "select",
                    "columns": ["项目", "确认付款", "结算金额"],
                },
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="哪些项目确认付款低于结算金额？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert [
        row["项目"] for row in result["tool_observations"][-1].data["result_rows"]
    ] == ["Project 1", "Project 3"]


def test_compare_dataframe_plan_supports_text_contains_and_lexical_order():
    table = _table(
        "contacts",
        [
            {"公司": "南京医药", "电话": "025-84552650", "规格": "L"},
            {"公司": "上海医药", "电话": "021-63730908", "规格": "LL"},
            {"公司": "其他公司", "电话": "010-12345678", "规格": "LLL"},
        ],
        ["公司", "电话", "规格"],
    )
    contains_spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "dataframe_steps": [
                {
                    "type": "filter",
                    "column": "公司",
                    "operator": "in",
                    "value": ["南京医药", "上海医药"],
                },
                {
                    "type": "filter",
                    "column": "电话",
                    "operator": "contains",
                    "value": "021",
                    "normalize": "text",
                },
                {"type": "select", "columns": ["公司", "电话"]},
            ],
        }
    )
    lexical_spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "dataframe_steps": [
                {
                    "type": "filter",
                    "column": "规格",
                    "operator": "gt",
                    "value": "L",
                    "normalize": "text",
                },
                {"type": "select", "columns": ["公司", "规格"]},
            ],
        }
    )

    def run(spec: QuerySpec) -> list[dict]:
        result = execute_react_action(
            {
                "input": InputPayload(user_query="比较文本字段"),
                "retrieved_tables": [table],
                "query_spec": spec,
                "pending_action": ReActAction(
                    tool_name="execute_table_plan",
                    rationale="test",
                ),
                "tool_observations": [],
                "route_history": [],
                "react_step": 1,
            }
        )
        return result["tool_observations"][-1].data["result_rows"]

    assert run(contains_spec) == [{"公司": "上海医药", "电话": "021-63730908"}]
    assert [row["规格"] for row in run(lexical_spec)] == ["LL", "LLL"]


def test_compare_dataframe_plan_ranks_mixed_dates_across_sheets():
    first = _table(
        "phase_a",
        [{"项目": "A", "预计结束日期": datetime(2025, 1, 2)}],
        ["项目", "预计结束日期"],
    ).model_copy(update={"sheet_name": "一期"})
    second = _table(
        "phase_b",
        [{"项目": "B", "预计结束日期": "2025年3月10日"}],
        ["项目", "预计结束日期"],
    ).model_copy(update={"sheet_name": "二期"})
    spec = QuerySpec.model_validate(
        {
            "operation": "compare",
            "target_table_indices": [0, 1],
            "combine_mode": "union",
            "dataframe_steps": [
                {
                    "type": "rank",
                    "by": "预计结束日期",
                    "order": "desc",
                    "limit": 1,
                    "normalize": "date",
                },
                {"type": "select", "columns": ["项目", "预计结束日期"]},
            ],
        }
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="所有工作表中哪个项目预计结束最晚？"),
            "retrieved_tables": [first, second],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["tool_observations"][-1].data["result_rows"] == [
        {"项目": "B", "预计结束日期": "2025年3月10日"}
    ]


def test_compare_legacy_period_difference_uses_calculation_executor():
    table = _table(
        "expenses",
        [
            {"日期": datetime(2022, 1, 1), "支出金额": 1100},
            {"日期": datetime(2023, 1, 1), "支出金额": 1510.61},
        ],
        ["日期", "支出金额"],
    )
    spec = QuerySpec(
        operation="compare",
        x_column="日期",
        value_column="支出金额",
        aggregation="difference",
        baseline_period="2022-01-01",
        target_period="2023-01-01",
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="2023年比2022年支出增加多少？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["compute_result"].value == 410.61


def test_grouped_growth_uses_each_groups_first_and_last_period():
    table = _table(
        "growth",
        [
            {"年份": 2023, "区域": "华北", "销售额": 100},
            {"年份": 2024, "区域": "华北", "销售额": 150},
            {"年份": 2023, "区域": "华东", "销售额": 200},
            {"年份": 2024, "区域": "华东", "销售额": 250},
        ],
        ["年份", "区域", "销售额"],
    )
    spec = QuerySpec(
        operation="calculate",
        target_table_index=0,
        x_column="年份",
        value_column="销售额",
        group_by="区域",
        aggregation="growth",
        baseline_period="2023",
        target_period="2024",
        sort_by="销售额",
        sort_order="desc",
        limit=10,
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="各区域2024年相比2023年的销售增长率"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="run_calculation",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    rows = result["tool_observations"][-1].data["result_rows"]
    assert rows == [
        {"区域": "华北", "销售额": 0.5},
        {"区域": "华东", "销售额": 0.25},
    ]


def test_table_ir_flattens_merged_multilevel_headers(tmp_path: Path):
    workbook_path = tmp_path / "年度经营分析.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "经营数据"
    sheet.merge_cells("A1:E1")
    sheet["A1"] = "年度经营分析表"
    sheet.merge_cells("B2:C2")
    sheet["B2"] = "销售统计"
    sheet.merge_cells("D2:E2")
    sheet["D2"] = "采购统计"
    sheet.append(["月份", "金额", "比例", "金额", "比例"])
    sheet.append(["1月", 400, "3.9%", 200, "3.9%"])
    sheet.append(["2月", 600, "5.9%", 300, "5.9%"])
    workbook.save(workbook_path)

    adapter = MiMoRAGAdapter(root=tmp_path)
    table = adapter._load_table_ir(
        table_id="annual",
        workbook_path=str(workbook_path),
        resolved_path=workbook_path,
        sheet_name="经营数据",
        chunk={"row_start": 1, "row_end": 5, "kind": "row_chunk"},
    )

    assert table.columns == [
        "月份",
        "销售统计 > 金额",
        "销售统计 > 比例",
        "采购统计 > 金额",
        "采购统计 > 比例",
    ]
    assert table.rows[0]["销售统计 > 金额"] == 400
    assert table.metadata["parser"] == "merged_multilevel_header_v2"


def test_table_ir_uses_retrieval_row_hint_to_skip_dashboard_area(tmp_path: Path):
    workbook_path = tmp_path / "运动会.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append([])
    sheet.append(["统计区域", "统计班级数", 8, "输入班级名称", "x年级x班1"])
    sheet.append(["查询结果", 29, 1])
    sheet.append([])
    sheet.append(["运动会名称", "校运会"])
    sheet.append([])
    sheet.append(["序号", "班级名称", "班主任", "参赛人数", "项目积分明细", "项目积分明细"])
    sheet.append(["序号", "班级名称", "班主任", "参赛人数", "50米", "200米"])
    sheet.append([1, "x年级x班1", "唐娜", 18, 3, 4])
    sheet.append([2, "x年级x班2", "韩磊", 15, 4, 3])
    workbook.save(workbook_path)

    table = MiMoRAGAdapter(root=tmp_path)._load_table_ir(
        table_id="sports",
        workbook_path=str(workbook_path),
        resolved_path=workbook_path,
        sheet_name="Sheet1",
        chunk={"row_start": 8, "row_end": 10, "kind": "row_chunk"},
    )

    assert table.metadata["header_rows"] == [7, 8]
    assert table.metadata["data_start_row"] == 9
    assert table.columns == [
        "序号",
        "班级名称",
        "班主任",
        "参赛人数",
        "项目积分明细 > 50米",
        "项目积分明细 > 200米",
    ]
    assert table.rows[0]["班主任"] == "唐娜"


def test_hybrid_header_parser_selects_detail_table_below_summary_region(
    tmp_path: Path,
    monkeypatch,
):
    workbook_path = tmp_path / "project_income.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "收支登记表"
    sheet.append(["今日日期", "总收入", "总支出"])
    sheet.append(["2024/2/18", 35693, 2770])
    sheet.append([])
    sheet.append(["日期", "业务摘要", "收入金额", "支出金额"])
    sheet.append(["2022/4/9", "工人工资", None, 400])
    sheet.append(["2022/4/10", "工程款", 1200, None])
    workbook.save(workbook_path)

    monkeypatch.setenv("TABREC_HEADER_PARSER_MODE", "hybrid")
    monkeypatch.setenv("TABREC_HEADER_CACHE", str(tmp_path / "header-cache.json"))
    monkeypatch.setattr(
        "tabrec_agent.integrations.mimo_rag.choose_header_parse_plan",
        lambda **_kwargs: {
            "min_row": 4,
            "max_row": 6,
            "min_col": 1,
            "max_col": 4,
            "title_rows": [],
            "header_rows": [4],
            "data_start_row": 5,
            "regions": [
                {
                    "min_row": 4,
                    "max_row": 6,
                    "min_col": 1,
                    "max_col": 4,
                    "title_rows": [],
                    "header_rows": [4],
                    "data_start_row": 5,
                    "kind": "detail",
                }
            ],
            "source": "llm",
        },
    )

    table = MiMoRAGAdapter(root=tmp_path)._load_table_ir(
        table_id="project_income",
        workbook_path=str(workbook_path),
        resolved_path=workbook_path,
        sheet_name="收支登记表",
        chunk={"row_start": 1, "row_end": 6, "kind": "row_chunk"},
    )

    assert table.columns == [
        "日期",
        "业务摘要",
        "收入金额",
        "支出金额",
    ]
    assert table.rows[0]["日期"] == "2022/4/9"
    assert table.rows[0]["支出金额"] == 400
    assert table.metadata["parser"] == "hybrid_header_parser_v1"
    assert table.metadata["parser_source"] == "llm"
    assert table.metadata["header_rows"] == [4]
    assert table.metadata["data_start_row"] == 5


def test_horizontal_project_matrix_is_transposed_into_entity_rows(tmp_path: Path):
    workbook_path = tmp_path / "project_matrix.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "项目提成明细"
    sheet.append([None, "项目收支报表"])
    sheet.append([None, "编制单位：", None, "制表人："])
    sheet.append([None, "项目", None, "项目1", "项目2", "项目3", "项目4"])
    sheet.append([None, "摘要", None, "内容1", "内容2", "内容3", "内容4"])
    sheet.append([None, "编号", None, "P-001", "P-002", "P-003", "P-004"])
    sheet.append([None, "合同类型", None, "软装合同", "工程合同", "设计合同", "主材合同"])
    sheet.append([None, "合同总额", None, 100, 200, 300, 400])
    workbook.save(workbook_path)

    table = MiMoRAGAdapter(root=tmp_path)._load_table_ir(
        table_id="project_matrix",
        workbook_path=str(workbook_path),
        resolved_path=workbook_path,
        sheet_name="项目提成明细",
        chunk={"row_start": 1, "row_end": 7, "kind": "row_chunk"},
    )

    assert table.metadata["parser"] == "horizontal_matrix_header_v1"
    assert "orientation_inferred_by_rule" in table.metadata["parser_issues"]
    assert table.columns == ["项目", "摘要", "编号", "合同类型", "合同总额"]
    assert table.rows[0] == {
        "项目": "项目1",
        "摘要": "内容1",
        "编号": "P-001",
        "合同类型": "软装合同",
        "合同总额": 100,
    }


def test_numeric_month_matrix_is_not_misclassified_as_horizontal_entities():
    workbook_path = (
        Path(__file__).resolve().parents[1]
        / "benchmark/data/chinese/spreadsheet/职场通用 (30).xlsx"
    )
    table = MiMoRAGAdapter(root=workbook_path.parent)._load_table_ir(
        table_id="income_matrix",
        workbook_path=str(workbook_path),
        resolved_path=workbook_path,
        sheet_name="Sheet30",
        chunk={"row_start": 1, "row_end": 16, "kind": "row_chunk"},
    )

    assert table.metadata["parser"] != "horizontal_matrix_header_v1"
    assert table.metadata["header_rows"] == [1]
    assert table.metadata["data_start_row"] == 2
    assert table.columns == [
        "姓名/月份",
        "1月",
        "2月",
        "3月",
        "4月",
        "5月",
        "6月",
        "7月",
        "8月",
        "9月",
        "10月",
        "11月",
        "12月",
    ]
    assert table.rows[1]["姓名/月份"] == "稻壳2"
    assert table.rows[1]["7月"] == 1592


def test_lookup_extracts_entity_filter_and_returns_target_cell_only():
    table = _table(
        "sports",
        [
            {"班级名称": "x年级x班1", "班主任": "唐娜", "总积分": 29},
            {"班级名称": "x年级x班2", "班主任": "韩磊", "总积分": 22},
        ],
        ["班级名称", "班主任", "总积分"],
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="x年级x班1的班主任是谁"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(operation="lookup", target_table_index=0),
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 2,
        }
    )

    assert result["compute_result"].value == "班主任：唐娜"
    assert result["query_spec"].filter_conditions == [
        {"column": "班级名称", "operator": "==", "value": "x年级x班1"}
    ]
    assert result["tool_observations"][-1].data["row_count"] == 1
    assert result["tool_observations"][-1].data["rows"] == [
        {"班级名称": "x年级x班1", "班主任": "唐娜"}
    ]
    assert result["compute_result"].cited_cells[0].value == "唐娜"


def test_year_filter_supports_excel_dates_and_chinese_year_text():
    table = _table(
        "buildings",
        [
            {"项目名称": "A", "竣工时间": datetime(1999, 3, 18), "建筑高度": 420},
            {"项目名称": "B", "竣工时间": "2000年", "建筑高度": 390},
            {"项目名称": "C", "竣工时间": datetime(2008, 8, 29), "建筑高度": 450},
            {"项目名称": "D", "竣工时间": "——", "建筑高度": 380},
        ],
        ["项目名称", "竣工时间", "建筑高度"],
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="2005年前建成的建筑有哪些"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(
                operation="lookup",
                target_table_index=0,
                value_column="项目名称",
                filter_conditions=[
                    {"column": "竣工时间", "operator": "<", "value": 2005}
                ],
            ),
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
                args={"table_index": 0},
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["compute_result"].value == "项目名称：A、B"
    assert result["tool_observations"][-1].data["row_count"] == 2


def test_qwen_planner_emits_normalized_query_spec(monkeypatch):
    table = _table(
        "annual",
        [{"月份": "1月", "销售统计 > 金额": 400}],
        ["月份", "销售统计 > 金额"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "visualize",
          "target_table_index": 0,
          "x_column": "月份",
          "y_column": "销售统计金额",
          "value_column": "销售统计金额",
          "aggregation": "sum",
          "chart_type": "pie",
          "limit": 12,
          "confidence": 0.91,
          "reason": "月度销售占比"
        }
        """,
    )

    spec = plan_query(
        "画出各月销售金额占比饼图",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
    )

    assert spec.planner == "dashscope:qwen-plus"
    assert spec.y_column == "销售统计 > 金额"
    assert spec.output_format == "chart"


def test_qwen_planner_accepts_null_optional_enum_fields(monkeypatch):
    table = _table(
        "sports",
        [{"班级名称": "x年级x班1", "班主任": "唐娜"}],
        ["班级名称", "班主任"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "lookup",
          "target_table_index": 0,
          "value_column": "班主任",
          "filter_conditions": [
            {"column": "班级名称", "operator": "==", "value": "x年级x班1"}
          ],
          "aggregation": null,
          "sort_order": null,
          "chart_type": null,
          "output_format": null,
          "limit": 1,
          "confidence": 0.96
        }
        """,
    )

    spec = plan_query(
        "x年级x班1的班主任是谁",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
    )

    assert spec.operation == "lookup"
    assert spec.value_column == "班主任"
    assert spec.chart_type == "bar"
    assert spec.aggregation == "none"
    assert spec.limit == 20


def test_qwen_planner_normalizes_dataframe_step_columns(monkeypatch):
    table = _table(
        "evaluation",
        [{"任务类型": "Lookup", "预期结果": "A", "实际结果": "A"}],
        ["任务类型", "预期结果", "实际结果"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "calculate",
          "target_table_indices": [0],
          "aggregation": "none",
          "dataframe_steps": [
            {
              "type": "derive",
              "output_column": "is_correct",
              "operator": "eq",
              "left_column": "预期 结果",
              "right_column": "实际 结果",
              "normalize": "auto"
            },
            {
              "type": "aggregate",
              "group_by": ["任务 类型"],
              "metrics": [
                {
                  "name": "正确率",
                  "operator": "mean",
                  "column": "is_correct",
                  "unit": "percent"
                }
              ]
            }
          ],
          "confidence": 0.93
        }
        """,
    )

    spec = plan_query(
        "按任务类型统计正确率",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
    )

    derive, aggregate = spec.dataframe_steps
    assert derive.left_column == "预期结果"
    assert derive.right_column == "实际结果"
    assert aggregate.group_by == ["任务类型"]
    assert spec.confidence == 0.93


def test_qwen_planner_emits_extrema_compare_plan_with_entity_columns(monkeypatch):
    table = _table(
        "scores",
        [{"姓名": "王五", "数学分数": 90}],
        ["姓名", "数学分数"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "compare",
          "target_table_indices": [0],
          "dataframe_steps": [
            {
              "type": "rank",
              "by": "数学 分数",
              "order": "desc",
              "limit": 1,
              "keep_ties": true,
              "normalize": "number"
            },
            {
              "type": "select",
              "columns": ["姓名", "数学 分数"],
              "distinct": true,
              "limit": 20
            }
          ],
          "confidence": 0.95,
          "reason": "保留数学最高分及并列考生"
        }
        """,
    )

    spec = plan_query(
        "在所有考生中，数学分数最高的是谁？",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="compare",
    )

    rank, select = spec.dataframe_steps
    assert rank.by == "数学分数"
    assert rank.keep_ties is True
    assert select.columns == ["姓名", "数学分数"]
    assert spec.confidence == 0.95


def test_qwen_planner_merges_alternative_equalities_on_one_column(monkeypatch):
    table = _table(
        "ledger",
        [
            {"Date": "2022/1/1", "ExpenditureAmount": 1100},
            {"Date": "2023/1/1", "ExpenditureAmount": 1510.61},
        ],
        ["Date", "ExpenditureAmount"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "compare",
          "aggregation": "difference",
          "target_period": "2023/1/1",
          "baseline_period": "2022/1/1",
          "filter_conditions": [
            {"column": "Date", "operator": "==", "value": "2022/1/1", "match_mode": "date"},
            {"column": "Date", "operator": "==", "value": "2023/1/1", "match_mode": "date"}
          ],
          "dataframe_steps": [
            {"type": "select", "columns": ["Date", "ExpenditureAmount"]}
          ],
          "confidence": 0.95
        }
        """,
    )

    spec = plan_query(
        "How much did expenditure increase?",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="compare",
    )

    assert spec.filter_conditions == [
        {
            "column": "Date",
            "operator": "in",
            "value": ["2022/1/1", "2023/1/1"],
            "match_mode": "date",
        }
    ]
    assert spec.dataframe_steps == []


def test_qwen_planner_drops_invalid_dataframe_metrics_for_period_difference(
    monkeypatch,
):
    table = _table(
        "ledger",
        [
            {"Date": "2022/1/1", "ExpenditureAmount": 1100},
            {"Date": "2023/1/1", "ExpenditureAmount": 1510.61},
        ],
        ["Date", "ExpenditureAmount"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "compare",
          "aggregation": "difference",
          "target_period": "2023/1/1",
          "baseline_period": "2022/1/1",
          "filter_conditions": [
            {
              "column": "Date",
              "operator": "in",
              "value": ["2022/1/1", "2023/1/1"],
              "match_mode": "date"
            }
          ],
          "dataframe_steps": [
            {
              "type": "aggregate",
              "metrics": [
                {
                  "name": "increase",
                  "operator": "difference",
                  "column": "ExpenditureAmount"
                }
              ]
            }
          ],
          "confidence": 0.94
        }
        """,
    )

    spec = plan_query(
        "How much did expenditure increase from 2022 to 2023?",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="compare",
    )

    assert spec.aggregation == "difference"
    assert spec.baseline_period == "2022/1/1"
    assert spec.target_period == "2023/1/1"
    assert spec.x_column == "Date"
    assert spec.value_column == "ExpenditureAmount"
    assert spec.dataframe_steps == []


def test_qwen_planner_repairs_nullable_select_limit(monkeypatch):
    table = _table(
        "projects",
        [{"项目": "运输机器人", "数量": "230套"}],
        ["项目", "数量"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "lookup",
          "answer_columns": ["项目", "数量"],
          "dataframe_steps": [
            {
              "type": "select",
              "columns": ["项目", "数量"],
              "limit": null
            }
          ],
          "confidence": 0.9
        }
        """,
    )

    spec = plan_query(
        "列出项目和数量",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="lookup",
    )

    assert spec.dataframe_steps[0].limit == 20


def test_qwen_planner_repairs_single_item_top_level_group_by(monkeypatch):
    table = _table(
        "projects",
        [
            {"项目名称": "运输机器人", "数量": "230套"},
            {"项目名称": "整车手板", "数量": "90套"},
        ],
        ["项目名称", "数量"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "calculate",
          "group_by": ["项目名称"],
          "value_column": "数量",
          "aggregation": "max",
          "confidence": 0.91
        }
        """,
    )

    spec = plan_query(
        "哪个项目的数量最多？",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="calculate",
    )

    assert spec.group_by == "项目名称"
    assert spec.planner == "dashscope:qwen-plus"


def test_qwen_planner_uses_numeric_rank_for_values_with_units(monkeypatch):
    table = _table(
        "projects",
        [
            {"项目": "整车手板", "数量": "90套"},
            {"项目": "运输机器人", "数量": "230套"},
            {"项目": "巡检机器人", "数量": "100套"},
        ],
        ["项目", "数量"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "compare",
          "answer_columns": ["项目", "数量"],
          "dataframe_steps": [
            {
              "type": "rank",
              "by": "数量",
              "order": "desc",
              "limit": 1,
              "keep_ties": true,
              "normalize": "text"
            },
            {
              "type": "select",
              "columns": ["项目", "数量"]
            }
          ],
          "confidence": 0.94
        }
        """,
    )

    spec = plan_query(
        "哪个项目的数量最多？",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="compare",
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="哪个项目的数量最多？"),
            "retrieved_tables": [table],
            "query_spec": spec,
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert spec.dataframe_steps[0].normalize == "number"
    assert result["tool_observations"][-1].data["result_rows"] == [
        {"项目": "运输机器人", "数量": "230套"}
    ]


def test_qwen_planner_completes_rank_only_plan_with_select(monkeypatch):
    table = _table(
        "scores",
        [{"姓名": "王五", "数学分数": 90}],
        ["姓名", "数学分数"],
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "lookup",
          "answer_columns": ["姓名", "数学分数"],
          "dataframe_steps": [
            {
              "type": "rank",
              "by": "数学分数",
              "order": "desc",
              "limit": 1,
              "keep_ties": true,
              "normalize": "number"
            }
          ],
          "confidence": 0.95
        }
        """,
    )

    spec = plan_query(
        "数学分数最高的是谁？",
        [table],
        [],
        MainAgentConfig(planner_provider="dashscope"),
        operation_hint="lookup",
    )

    assert [step.type for step in spec.dataframe_steps] == ["rank", "select"]
    assert spec.dataframe_steps[-1].columns == ["姓名", "数学分数"]


def test_qwen_planner_normalizes_source_candidate_indices_to_table_ids(monkeypatch):
    tables = [
        _table("edition_a", [{"项目": "A", "收入": 100}], ["项目", "收入"]),
        _table("edition_b", [{"项目": "A", "收入": 130}], ["项目", "收入"]),
    ]
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(
        "tabrec_agent.integrations.qwen_planner._chat_completion",
        lambda payload, api_key, config: """
        {
          "operation": "lookup",
          "target_table_indices": [0, 1],
          "source_action": "ask_user_select_table",
          "source_question": "请选择数据版本。",
          "source_candidate_table_ids": [0, 1],
          "confidence": 0.82
        }
        """,
    )

    spec = plan_query(
        "A项目收入是多少？",
        tables,
        [],
        MainAgentConfig(planner_provider="dashscope"),
    )

    assert spec.source_action == "ask_user_select_table"
    assert spec.source_candidate_table_ids == ["edition_a", "edition_b"]


def test_exact_date_filter_matches_chinese_date_against_excel_datetime():
    table = _table(
        "expenses",
        [
            {"日期": datetime(2022, 4, 9), "支出金额": 400},
            {"日期": datetime(2022, 4, 10), "支出金额": 500},
        ],
        ["日期", "支出金额"],
    )
    result = execute_react_action(
        {
            "input": InputPayload(user_query="2022年4月9日的支出金额是多少？"),
            "retrieved_tables": [table],
            "query_spec": QuerySpec(
                operation="lookup",
                value_column="支出金额",
                answer_columns=["支出金额"],
                filter_conditions=[
                    {
                        "column": "日期",
                        "operator": "==",
                        "value": "2022年4月9日",
                        "match_mode": "date",
                    }
                ],
            ),
            "pending_action": ReActAction(
                tool_name="execute_table_plan",
                rationale="test",
            ),
            "tool_observations": [],
            "route_history": [],
            "react_step": 1,
        }
    )

    assert result["compute_result"].value == "支出金额：400"
    assert result["tool_observations"][-1].data["row_count"] == 1
