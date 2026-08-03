from tabrec_agent.analysis_tools import (
    analyze_relationship,
    build_summary_evidence,
    profile_table,
)
from tabrec_agent.main_agent import MainAgent
from tabrec_agent.nodes.react_loop import _infer_analysis_columns
from tabrec_agent.nodes.synthesize import _relationship_analysis_answer
from tabrec_agent.schemas import InputPayload, MainAgentConfig, TableIR


def _table(columns: list[str], rows: list[dict]) -> TableIR:
    return TableIR(
        table_id="analysis-table",
        workbook_id="analysis.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:D30",
        title="Analysis table",
        columns=columns,
        rows=rows,
    )


def test_numeric_relationship_reports_correlation_and_significance():
    table = _table(
        ["投入", "产出"],
        [
            {"投入": 1, "产出": 2},
            {"投入": 2, "产出": 4},
            {"投入": 3, "产出": 6},
            {"投入": 4, "产出": 8},
            {"投入": 5, "产出": 10},
        ],
    )

    result = analyze_relationship(table, ["投入", "产出"])
    analysis = result["analyses"][0]

    assert analysis["method"] == "correlation"
    assert analysis["pearson_r"] == 1.0
    assert analysis["significant"] is True


def test_relationship_answer_explains_evidence_and_limits():
    answer = _relationship_analysis_answer(
        {
            "method": "type_aware_relationship_analysis",
            "analyses": [
                {
                    "columns": ["建筑面积", "造价"],
                    "method": "correlation",
                    "sample_size": 27,
                    "status": "completed",
                    "pearson_r": 0.9264,
                    "pearson_p_value": 0.000001,
                    "spearman_rho": 0.8812,
                    "significant": True,
                    "conclusion": "Pearson r=0.9264，呈强正相关，达到统计显著。",
                }
            ],
            "warnings": [],
        }
    )

    assert "建筑面积较大时，造价通常也较高" in answer
    assert "Pearson 相关系数 r = 0.9264" in answer
    assert "有效配对样本量 n = 27" in answer
    assert "不能单凭相关系数证明因果关系" in answer


def test_relationship_target_avoids_unrequested_predictor_pairs():
    table = _table(
        ["原材料", "人工", "单位成本"],
        [
            {"原材料": 1, "人工": 8, "单位成本": 2},
            {"原材料": 2, "人工": 6, "单位成本": 4},
            {"原材料": 3, "人工": 4, "单位成本": 6},
            {"原材料": 4, "人工": 2, "单位成本": 8},
        ],
    )

    result = analyze_relationship(
        table,
        ["原材料", "人工", "单位成本"],
        target_column="单位成本",
    )

    assert [item["columns"] for item in result["analyses"]] == [
        ["原材料", "单位成本"],
        ["人工", "单位成本"],
    ]


def test_categorical_relationship_runs_chi_square_with_evidence_table():
    table = _table(
        ["年级", "状态"],
        [
            *[{"年级": "一年级", "状态": "在籍"} for _ in range(8)],
            *[{"年级": "一年级", "状态": "转出"} for _ in range(2)],
            *[{"年级": "三年级", "状态": "在籍"} for _ in range(2)],
            *[{"年级": "三年级", "状态": "转出"} for _ in range(8)],
        ],
    )

    result = analyze_relationship(table, ["年级", "状态"])
    analysis = result["analyses"][0]

    assert analysis["method"] == "chi_square"
    assert analysis["degrees_of_freedom"] == 1
    assert analysis["significant"] is True
    assert analysis["contingency_table"]["一年级"]["在籍"] == 8


def test_profile_marks_constant_columns_as_not_suitable_for_correlation():
    table = _table(
        ["借款期限", "月息", "利息"],
        [
            {"借款期限": 12, "月息": 0.01, "利息": 277.68},
            {"借款期限": 12, "月息": 0.01, "利息": 500.0},
            {"借款期限": 12, "月息": 0.01, "利息": 1188.0},
        ],
    )

    profile = profile_table(table)
    result = analyze_relationship(table, ["借款期限", "月息", "利息"])

    assert profile["constant_columns"] == ["借款期限", "月息"]
    assert result["analyses"][0]["status"] == "not_analyzable"
    assert "常量" in result["analyses"][0]["conclusion"]


def test_summary_evidence_uses_all_rows_and_detects_totals():
    table = _table(
        ["项目", "金额"],
        [
            {"项目": "工资", "金额": 1000},
            {"项目": "奖金", "金额": 500},
            {"项目": "合计", "金额": 1500},
        ],
    )

    result = build_summary_evidence(table)

    assert result["row_count"] == 3
    assert result["numeric_columns"]["金额"]["sum"] == 3000.0
    assert result["detected_total_rows"][0]["values"]["金额"] == 1500


def test_analysis_column_inference_keeps_independently_requested_short_field():
    columns = ["Unit", "UnitCost", "Monthly Interest", "Interest"]

    inferred = _infer_analysis_columns(
        "Analyze Unit Cost, Monthly Interest, and Interest",
        columns,
    )

    assert inferred == ["UnitCost", "Monthly Interest", "Interest"]


def test_profile_recovers_embedded_headers_from_generic_columns():
    table = _table(
        ["column_1", "column_2", "column_3"],
        [
            {"column_1": "Loan Project", "column_2": "Loan Project", "column_3": "Loan Project"},
            {"column_1": "Loan Term", "column_2": "Monthly Interest", "column_3": "Interest"},
            {"column_1": 12, "column_2": 0.01, "column_3": 1188},
            {"column_1": 12, "column_2": 0.01, "column_3": 500},
        ],
    )

    result = profile_table(table, ["column_1", "column_2", "column_3"])

    assert list(result["columns"]) == ["Loan Term", "Monthly Interest", "Interest"]
    assert result["row_count"] == 2
    assert result["column_aliases"]["column_2"] == "Monthly Interest"


def test_mock_graph_runs_profile_then_relationship_analysis():
    agent = MainAgent(
        mode="react",
        config=MainAgentConfig(
            planner_provider="rule",
            enable_llm_synthesis=False,
            enable_llm_review=False,
        ),
    )

    result = agent.invoke(
        InputPayload(
            user_query="Analyze the relationship between year and revenue",
            index_name="mock_excel_index",
        )
    )

    assert result["task_route"].operation == "analyze"
    assert result["query_spec"].analysis_type == "relationship"
    assert result["query_spec"].analysis_columns == ["year", "revenue"]
    assert [item.tool_name for item in result["tool_observations"]] == [
        "profile_table",
        "analyze_relationship",
    ]
    assert result["compute_result"].success is True
    assert result["artifact_review"].passed is True
