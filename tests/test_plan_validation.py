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
