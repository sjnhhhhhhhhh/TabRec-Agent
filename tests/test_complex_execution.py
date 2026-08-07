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
    assert table.columns == ["项目", "摘要", "编号", "合同类型", "合同总额"]
    assert table.rows[0] == {
        "项目": "项目1",
        "摘要": "内容1",
        "编号": "P-001",
        "合同类型": "软装合同",
        "合同总额": 100,
    }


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
