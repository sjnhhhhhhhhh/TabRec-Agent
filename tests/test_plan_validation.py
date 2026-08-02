from tabrec_agent.plan_validation import assess_query_spec
from tabrec_agent.nodes.react_loop import _needs_exploration
from tabrec_agent.schemas import InputPayload, MainAgentConfig, QuerySpec, TableIR


def _table() -> TableIR:
    return TableIR(
        table_id="sales",
        workbook_id="sales.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C4",
        columns=["月份", "销售额", "班主任"],
        rows=[
            {"月份": "1月", "销售额": 100, "班主任": "唐娜"},
            {"月份": "2月", "销售额": 200, "班主任": "韩磊"},
        ],
    )


def test_valid_lookup_preserves_high_planner_confidence():
    assessed = assess_query_spec(
        "1月的班主任是谁",
        QuerySpec(
            operation="lookup",
            value_column="班主任",
            filter_conditions=[{"column": "月份", "operator": "==", "value": "1月"}],
            confidence=0.94,
        ),
        [_table()],
    )

    assert assessed.planner_confidence == 0.94
    assert assessed.structural_confidence == 1.0
    assert assessed.confidence == 0.94
    assert assessed.validation_issues == []


def test_self_confident_but_incomplete_lookup_is_capped_below_exploration_threshold():
    assessed = assess_query_spec(
        "1月的班主任是谁",
        QuerySpec(operation="lookup", confidence=0.99),
        [_table()],
    )

    assert assessed.planner_confidence == 0.99
    assert assessed.structural_confidence <= 0.45
    assert assessed.confidence < 0.6
    assert "Lookup 计划没有指定用户真正询问的回答字段。" in assessed.validation_issues
    assert _needs_exploration(
        {
            "input": InputPayload(user_query="1月的班主任是谁"),
            "config": MainAgentConfig(exploration_confidence_threshold=0.6),
            "tool_observations": [],
        },
        assessed,
    )


def test_visual_plan_requires_axes_labels_and_numeric_values():
    assessed = assess_query_spec(
        "按月份画销售额柱状图",
        QuerySpec(
            operation="visualize",
            x_column="月份",
            y_column="班主任",
            confidence=0.96,
        ),
        [_table()],
    )

    assert assessed.confidence < 0.6
    assert "可视化计划缺少标题或横纵轴名称。" in assessed.validation_issues
    assert "可视化纵轴没有可识别的数值数据。" in assessed.validation_issues


def test_province_chart_rejects_project_name_as_missing_group_dimension():
    table = TableIR(
        table_id="buildings",
        workbook_id="buildings.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["项目名称", "建筑高度"],
        rows=[
            {"项目名称": "上海中心", "建筑高度": 632},
            {"项目名称": "中信广场（广州）", "建筑高度": 391},
        ],
    )
    assessed = assess_query_spec(
        "全国超高层建筑各省份有多少栋？画柱状图",
        QuerySpec(
            operation="visualize",
            x_column="项目名称",
            group_by="项目名称",
            aggregation="count",
            chart_title="各省份建筑数量",
            x_axis_label="省份",
            y_axis_label="数量（栋）",
            confidence=0.99,
        ),
        [table],
    )

    assert assessed.confidence < 0.6
    assert assessed.validation_checks["province_dimension_available"] is False
    assert assessed.validation_checks["province_dimension_preserved"] is False
    assert any("不能用城市、区县或项目名称代替" in issue for issue in assessed.validation_issues)


def test_dataframe_calculation_plan_is_valid_without_legacy_aggregation():
    table = _table().model_copy(
        update={
            "columns": ["任务类型", "预期结果", "实际结果"],
            "rows": [
                {"任务类型": "Lookup", "预期结果": "A", "实际结果": "A"},
            ],
        }
    )
    assessed = assess_query_spec(
        "按任务类型统计正确率",
        QuerySpec.model_validate(
            {
                "operation": "calculate",
                "confidence": 0.95,
                "dataframe_steps": [
                    {
                        "type": "derive",
                        "output_column": "is_correct",
                        "operator": "eq",
                        "left_column": "预期结果",
                        "right_column": "实际结果",
                    },
                    {
                        "type": "aggregate",
                        "group_by": ["任务类型"],
                        "metrics": [
                            {
                                "name": "正确率",
                                "operator": "mean",
                                "column": "is_correct",
                                "unit": "percent",
                            }
                        ],
                    },
                ],
            }
        ),
        [table],
    )

    assert assessed.validation_checks["dataframe_steps_valid"] is True
    assert assessed.confidence == 0.95


def test_dataframe_calculation_plan_rejects_missing_source_column():
    assessed = assess_query_spec(
        "统计正确率",
        QuerySpec.model_validate(
            {
                "operation": "calculate",
                "confidence": 0.99,
                "dataframe_steps": [
                    {
                        "type": "derive",
                        "output_column": "is_correct",
                        "operator": "eq",
                        "left_column": "预期结果",
                        "right_column": "不存在的实际结果",
                    },
                    {
                        "type": "aggregate",
                        "metrics": [
                            {
                                "name": "正确率",
                                "operator": "mean",
                                "column": "is_correct",
                                "unit": "percent",
                            }
                        ],
                    },
                ],
            }
        ),
        [_table()],
    )

    assert assessed.confidence < 0.6
    assert "不存在的字段" in "".join(assessed.validation_issues)


def test_compare_dataframe_plan_does_not_require_legacy_grouping_shape():
    assessed = assess_query_spec(
        "工程量最小的项目是什么？",
        QuerySpec.model_validate(
            {
                "operation": "compare",
                "confidence": 0.96,
                "dataframe_steps": [
                    {
                        "type": "rank",
                        "by": "销售额",
                        "order": "asc",
                        "limit": 1,
                        "keep_ties": True,
                        "normalize": "number",
                    },
                    {
                        "type": "select",
                        "columns": ["月份", "销售额"],
                    },
                ],
            }
        ),
        [_table()],
    )

    assert assessed.validation_checks["comparison_dataframe_steps_valid"] is True
    assert assessed.confidence == 0.96


def test_compare_difference_with_dataframe_steps_still_requires_periods():
    assessed = assess_query_spec(
        "2023年1月1日相比2022年1月1日增加了多少？",
        QuerySpec.model_validate(
            {
                "operation": "compare",
                "aggregation": "difference",
                "confidence": 0.98,
                "dataframe_steps": [
                    {
                        "type": "filter",
                        "column": "月份",
                        "operator": "in",
                        "value": ["1月", "2月"],
                    },
                    {
                        "type": "select",
                        "columns": ["月份", "销售额"],
                    },
                ],
            }
        ),
        [_table()],
    )

    assert assessed.validation_checks["comparison_periods_present"] is False
    assert assessed.confidence < 0.6


def test_single_table_period_difference_is_a_valid_compare_shape():
    assessed = assess_query_spec(
        "2月相比1月增加了多少？",
        QuerySpec(
            operation="compare",
            x_column="月份",
            value_column="销售额",
            aggregation="difference",
            baseline_period="1月",
            target_period="2月",
            confidence=0.96,
        ),
        [_table()],
    )

    assert assessed.validation_checks["comparison_shape_present"] is True
    assert assessed.validation_issues == []
    assert assessed.confidence == 0.96


def test_explicit_top_k_and_year_boundary_must_be_preserved():
    table = _table().model_copy(
        update={
            "columns": ["建筑", "竣工时间", "楼高"],
            "rows": [
                {"建筑": "A", "竣工时间": 2001, "楼高": 400},
                {"建筑": "B", "竣工时间": 2003, "楼高": 350},
            ],
        }
    )
    assessed = assess_query_spec(
        "列出2005年之前楼高最高的前三名",
        QuerySpec(
            operation="lookup",
            value_column="建筑",
            sort_by="楼高",
            limit=20,
            confidence=0.98,
        ),
        [table],
    )

    assert assessed.confidence < 0.6
    assert "用户要求前 3 项，但计划 limit=20。" in assessed.validation_issues
    assert "问题中的时间边界 2005 没有进入筛选或期间参数。" in assessed.validation_issues
