from tabrec_agent.nodes.output_review import prepare_output_repair, review_output
from tabrec_agent.schemas import (
    ArtifactReview,
    CellCitation,
    ComputeResult,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    TableIR,
    ToolObservation,
)


def _table() -> TableIR:
    return TableIR(
        table_id="buildings",
        workbook_id="buildings.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C3",
        columns=["城市", "楼高", "总投资"],
        rows=[
            {"城市": "上海", "楼高": 420, "总投资": 216},
            {"城市": "广州", "楼高": 390, "总投资": 176},
        ],
    )


def test_output_repair_preserves_the_last_valid_plan():
    spec = QuerySpec(
        operation="lookup",
        value_column="楼高",
        answer_columns=["楼高"],
        confidence=0.9,
    )
    repaired = prepare_output_repair(
        {
            "artifact_review": ArtifactReview(
                passed=False,
                reason="证据不足",
                issues=["证据不足"],
                repair_target="explore",
            ),
            "query_spec": spec,
            "exploration_report": object(),
            "explorer_observations": [object()],
            "tool_observations": [],
            "route_history": [],
        }
    )

    assert "query_spec" not in repaired
    assert repaired["exploration_report"] is None
    assert repaired["explorer_observations"] == []


def test_output_repair_preserves_raw_workbook_observations():
    raw = ToolObservation(
        tool_name="inspect_region",
        success=True,
        message="Inspected A1:C4.",
        data={"rows": [{"row": 1, "cells": []}]},
    )
    repaired = prepare_output_repair(
        {
            "artifact_review": ArtifactReview(
                passed=False,
                reason="答案需要重新计算",
                issues=["答案需要重新计算"],
                repair_target="explore",
            ),
            "tool_observations": [
                raw,
                ToolObservation(
                    tool_name="run_pandas_sandbox",
                    success=False,
                    message="bad code",
                ),
            ],
            "route_history": [],
        }
    )

    assert repaired["tool_observations"] == [raw]


def test_output_review_trusts_deterministic_total_without_llm_override(monkeypatch):
    monkeypatch.setattr(
        "tabrec_agent.nodes.output_review._llm_review",
        lambda _state: (_ for _ in ()).throw(AssertionError("must not call LLM")),
    )
    result = review_output(
        {
            "input": InputPayload(user_query="What is the quantity?", index_name="benchmark"),
            "config": MainAgentConfig(enable_llm_review=True),
            "retrieval_hits": [object()],
            "query_spec": QuerySpec(
                operation="lookup",
                value_column="Quantity",
                answer_columns=["Quantity"],
            ),
            "compute_result": ComputeResult(value="9, 8", success=True),
            "final_answer": FinalAnswer(
                answer="Quantity分别为9、8，合计17。",
                confidence=0.9,
            ),
            "tool_observations": [
                ToolObservation(
                    tool_name="execute_table_plan",
                    success=True,
                    message="9, 8",
                    data={
                        "answer_columns": ["Quantity"],
                        "answer_rows": [{"Quantity": 9}, {"Quantity": 8}],
                        "matched_rows_full": [{"Quantity": 9}, {"Quantity": 8}],
                    },
                )
            ],
            "review_step": 1,
        }
    )

    assert result["artifact_review"].passed is True


def test_output_review_trusts_verified_period_difference_without_llm_override(
    monkeypatch,
):
    monkeypatch.setattr(
        "tabrec_agent.nodes.output_review._llm_review",
        lambda _state: (_ for _ in ()).throw(AssertionError("must not call LLM")),
    )
    result = review_output(
        {
            "input": InputPayload(
                user_query=(
                    "How much did the expenditure amount increase on January 1, "
                    "2023, compared to January 1, 2022?"
                ),
                index_name="benchmark",
            ),
            "config": MainAgentConfig(enable_llm_review=True),
            "retrieval_hits": [object()],
            "query_spec": QuerySpec(
                operation="compare",
                x_column="Date",
                value_column="ExpenditureAmount",
                aggregation="difference",
                baseline_period="2022/1/1",
                target_period="2023/1/1",
            ),
            "compute_result": ComputeResult(
                value=410.61,
                success=True,
                cited_cells=[
                    CellCitation(
                        table_id="ledger",
                        row=2,
                        column="ExpenditureAmount",
                        value=1100,
                    ),
                    CellCitation(
                        table_id="ledger",
                        row=14,
                        column="ExpenditureAmount",
                        value=1510.61,
                    ),
                ],
            ),
            "final_answer": FinalAnswer(
                answer="The expenditure amount increased by 410.61 yuan.",
                confidence=0.95,
            ),
            "tool_observations": [
                ToolObservation(
                    tool_name="run_calculation",
                    success=True,
                    message="difference(ExpenditureAmount) = 410.61",
                    data={
                        "operation": "difference",
                        "rows_used": 2,
                        "result_rows": [
                            {"Date": "2022/1/1", "ExpenditureAmount": 1100},
                            {"Date": "2023/1/1", "ExpenditureAmount": 1510.61},
                        ],
                    },
                )
            ],
            "review_step": 1,
        }
    )

    assert result["artifact_review"].passed is True


def test_output_review_rejects_chart_using_wrong_explicit_metric():
    state = {
        "input": InputPayload(
            user_query="画出各城市的楼高柱状图",
            index_name="mock_excel_index",
        ),
        "config": MainAgentConfig(enable_llm_review=False),
        "retrieval_hits": [object()],
        "retrieved_tables": [_table()],
        "query_spec": QuerySpec(
            operation="visualize",
            target_table_index=0,
            x_column="城市",
            y_column="总投资",
            chart_title="各城市总投资",
            x_axis_label="城市",
            y_axis_label="总投资",
        ),
        "compute_result": ComputeResult(
            value="chart",
            success=True,
            cited_cells=[
                CellCitation(table_id="buildings", row=1, column="总投资", value=216)
            ],
        ),
        "final_answer": FinalAnswer(
            answer="已生成图表。",
            confidence=0.9,
        ),
        "tool_observations": [
            ToolObservation(
                tool_name="generate_chart",
                success=True,
                message="chart",
                data={
                    "chart_type": "bar",
                    "x_column": "城市",
                    "y_column": "总投资",
                    "x_axis_label": "城市",
                    "y_axis_label": "总投资",
                    "title": "各城市总投资",
                    "rows": [
                        {"城市": "上海", "总投资": 216},
                        {"城市": "广州", "总投资": 176},
                    ],
                },
            )
        ],
        "review_step": 1,
    }

    result = review_output(state)

    assert result["artifact_review"].passed is False
    assert result["artifact_review"].repair_target == "plan"
    assert "楼高" in result["artifact_review"].reason


def test_output_review_rejects_generic_evidence_columns():
    state = {
        "input": InputPayload(
            user_query="x年级x班1的班主任是谁",
            index_name="mock_excel_index",
        ),
        "config": MainAgentConfig(enable_llm_review=False),
        "retrieval_hits": [object()],
        "query_spec": QuerySpec(operation="lookup"),
        "compute_result": ComputeResult(
            value="唐娜",
            success=True,
            cited_cells=[
                CellCitation(table_id="sports", row=8, column="column_3", value="唐娜")
            ],
        ),
        "final_answer": FinalAnswer(answer="班主任：唐娜", confidence=0.9),
        "tool_observations": [
            ToolObservation(
                tool_name="execute_table_plan",
                success=True,
                message="唐娜",
                data={
                    "rows": [{"column_2": "x年级x班1", "column_3": "唐娜"}],
                    "value_column": "column_3",
                },
            )
        ],
        "review_step": 1,
    }

    result = review_output(state)

    assert result["artifact_review"].passed is False
    assert result["artifact_review"].repair_target == "explore"


def test_output_review_accepts_percentage_column_for_amount_share_question():
    table = TableIR(
        table_id="annual",
        workbook_id="annual.xlsx",
        sheet_id="data",
        sheet_name="data",
        cell_range="A1:C3",
        columns=["月份", "销售统计 > 金额", "销售统计 > 比例"],
        rows=[
            {"月份": "1月", "销售统计 > 金额": 200, "销售统计 > 比例": 0.4},
            {"月份": "2月", "销售统计 > 金额": 300, "销售统计 > 比例": 0.6},
        ],
    )
    state = {
        "input": InputPayload(
            user_query="画出各月销售统计金额占比饼图",
            index_name="mock_excel_index",
        ),
        "config": MainAgentConfig(enable_llm_review=False),
        "retrieval_hits": [object()],
        "retrieved_tables": [table],
        "query_spec": QuerySpec(
            operation="visualize",
            x_column="月份",
            y_column="销售统计 > 比例",
            chart_type="pie",
        ),
        "compute_result": ComputeResult(
            value="chart",
            success=True,
            cited_cells=[
                CellCitation(
                    table_id="annual",
                    row=1,
                    column="销售统计 > 比例",
                    value=0.4,
                )
            ],
        ),
        "final_answer": FinalAnswer(answer="已生成各月销售金额占比饼图。", confidence=0.9),
        "tool_observations": [
            ToolObservation(
                tool_name="generate_chart",
                success=True,
                message="chart",
                data={
                    "chart_type": "pie",
                    "x_column": "月份",
                    "y_column": "销售统计 > 比例",
                    "x_axis_label": "月份",
                    "y_axis_label": "销售金额占比",
                    "title": "各月销售统计金额占比",
                    "rows": [
                        {"月份": "1月", "销售统计 > 比例": 0.4},
                        {"月份": "2月", "销售统计 > 比例": 0.6},
                    ],
                },
            )
        ],
        "review_step": 1,
    }

    assert review_output(state)["artifact_review"].passed is True
