import pandas as pd

from tabrec_agent.integrations.qwen_planner import _build_prompt
from tabrec_agent.nodes.react_loop import (
    _apply_filters,
    _enrich_lookup_spec,
    _execute_table_plan,
)
from tabrec_agent.schemas import InputPayload, QuerySpec, ReActAction, TableIR


def _student_table() -> TableIR:
    return TableIR(
        table_id="students",
        workbook_id="students.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:F3",
        columns=["学号", "姓名", "班级", "数学成绩", "科学成绩"],
        rows=[
            {
                "学号": 3,
                "姓名": "王五",
                "班级": "三年级2班",
                "数学成绩": 92,
                "科学成绩": 94,
            }
        ],
    )


def test_planner_prompt_contains_every_column_name():
    columns = [f"column_{index}" for index in range(1, 31)]
    table = TableIR(
        table_id="wide",
        workbook_id="wide.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:AD2",
        columns=columns,
        rows=[{column: index for index, column in enumerate(columns, start=1)}],
    )

    prompt = _build_prompt(
        "What is column 30?",
        [table],
        [],
        operation_hint="lookup",
        observations=[],
        repair_feedback="",
    )

    assert '"column_count": 30' in prompt
    assert '"column_30"' in prompt


def test_executor_enrichment_does_not_override_planner_answer_column():
    spec = QuerySpec(
        operation="lookup",
        value_column="姓名",
        answer_columns=["姓名"],
        filter_conditions=[
            {"column": "班级", "operator": "==", "value": "三年级2班"},
            {"column": "数学成绩", "operator": "==", "value": 92},
        ],
    )

    enriched = _enrich_lookup_spec(
        "在三年级2班中，谁的数学成绩是92分？",
        spec,
        _student_table(),
    )

    assert enriched.answer_columns == ["姓名"]
    assert enriched.value_column == "姓名"


def test_identifier_equality_prefers_exact_text():
    frame = pd.DataFrame({"序号": ["(4)", 4], "项目名称": ["主项目", "子项目"]})

    result = _apply_filters(
        frame,
        [
            {
                "column": "序号",
                "operator": "==",
                "value": "(4)",
                "match_mode": "exact_text",
            }
        ],
    )

    assert result["项目名称"].tolist() == ["主项目"]


def test_same_column_contains_variants_are_or_conditions():
    frame = pd.DataFrame(
        {
            "知识内容": [
                "Motion of charged particles in a uniform magnetic field",
                "Circular Motion of Charged Particles in a Uniform Magnetic Field",
                "Projectile Motion",
            ]
        }
    )

    result = _apply_filters(
        frame,
        [
            {
                "column": "知识内容",
                "operator": "contains",
                "value": "motion of charged particles in a uniform magnetic field",
            },
            {
                "column": "知识内容",
                "operator": "contains",
                "value": "circular motion of charged particles in a uniform magnetic field",
            },
        ],
    )

    assert len(result) == 2


def test_lookup_execution_keeps_full_rows_until_review():
    state = {
        "input": InputPayload(
            user_query="在三年级2班中，谁的数学成绩是92分？",
            index_name="benchmark",
        ),
        "query_spec": QuerySpec(
            operation="lookup",
            value_column="姓名",
            answer_columns=["姓名"],
            filter_conditions=[
                {"column": "班级", "operator": "==", "value": "三年级2班"},
                {"column": "数学成绩", "operator": "==", "value": 92},
            ],
        ),
        "retrieved_tables": [_student_table()],
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    result = _execute_table_plan(
        state,
        ReActAction(
            tool_name="execute_table_plan",
            rationale="execute validated lookup",
            args={"table_index": 0},
        ),
    )
    data = result["tool_observations"][-1].data

    assert data["answer_columns"] == ["姓名"]
    assert data["answer_rows"] == [{"姓名": "王五"}]
    assert data["matched_rows_full"][0]["科学成绩"] == 94
    assert result["query_spec"].value_column == "姓名"


def test_lookup_unions_all_selected_worksheets_and_preserves_sources():
    first = TableIR(
        table_id="physics_sheet_1",
        workbook_id="physics.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B3",
        columns=["题号", "知识内容"],
        rows=[
            {"题号": 16, "知识内容": "Motion of charged particles in a uniform magnetic field"}
        ],
        metadata={"data_start_row": 2},
    )
    second = TableIR(
        table_id="physics_sheet_2",
        workbook_id="physics.xlsx",
        sheet_id="Sheet2",
        sheet_name="Sheet2",
        cell_range="A1:B3",
        columns=["题号", "知识内容"],
        rows=[
            {"题号": 20, "知识内容": "Projectile Motion"},
            {"题号": 21, "知识内容": "Circular Motion of Charged Particles in a Uniform Magnetic Field"},
        ],
        metadata={"data_start_row": 2},
    )
    state = {
        "input": InputPayload(user_query="在所有工作表中，哪些题涉及带电粒子在匀强磁场中的运动？"),
        "query_spec": QuerySpec(
            operation="lookup",
            target_table_index=0,
            target_table_indices=[0, 1],
            answer_columns=["题号"],
            value_column="题号",
            filter_conditions=[
                {
                    "column": "知识内容",
                    "operator": "contains",
                    "value": [
                        "motion of charged particles in a uniform magnetic field",
                        "circular motion of charged particles in a uniform magnetic field",
                    ],
                }
            ],
        ),
        "retrieved_tables": [first, second],
        "tool_observations": [],
        "route_history": [],
        "react_step": 1,
    }

    result = _execute_table_plan(
        state,
        ReActAction(tool_name="execute_table_plan", rationale="cross-sheet lookup"),
    )
    observation = result["tool_observations"][-1]

    assert observation.success is True
    assert observation.data["combine_mode"] == "union"
    assert observation.data["executed_table_indices"] == [0, 1]
    assert observation.data["answer_rows"] == [
        {"题号": 16, "来源工作簿": "physics.xlsx", "来源工作表": "Sheet1"},
        {"题号": 21, "来源工作簿": "physics.xlsx", "来源工作表": "Sheet2"},
    ]
    assert [row["来源工作表"] for row in observation.data["rows"]] == [
        "Sheet1",
        "Sheet2",
    ]
    assert [item.table_id for item in result["compute_result"].cited_cells] == [
        "physics_sheet_1",
        "physics_sheet_2",
    ]
