from tabrec_agent.langchain_baseline import ExcelToolSession
from tabrec_agent.pandas_sandbox import run_pandas_code
from tabrec_agent.schemas import TableIR


def _table() -> TableIR:
    return TableIR(
        table_id="buildings:Sheet1",
        workbook_id="buildings.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:B4",
        columns=["项目名称", "省份"],
        rows=[
            {"项目名称": "项目A", "省份": "上海市"},
            {"项目名称": "项目B", "省份": "上海市"},
            {"项目名称": "项目C", "省份": "广东省"},
        ],
        metadata={"data_start_row": 2},
    )


def test_sandbox_does_not_use_aggregate_result_as_evidence() -> None:
    output = run_pandas_code(
        "result = df.groupby('省份').size().reset_index(name='数量')",
        {"table_0": _table().rows},
    )

    assert output.success is True
    assert output.result_rows == [
        {"省份": "上海市", "数量": 2},
        {"省份": "广东省", "数量": 1},
    ]
    assert output.evidence_rows == []
    assert output.evidence_provided is False


def test_tool_session_falls_back_to_provenance_bearing_source_rows() -> None:
    session = ExcelToolSession([_table()])
    output = session.run_pandas(
        "result = df.groupby('省份').size().reset_index(name='数量')"
    )

    assert output["result_rows"][0] == {"省份": "上海市", "数量": 2}
    assert output["evidence_source"] == "source_preview"
    # A preview is not evidence: it must not be offered under that name.
    assert "evidence_rows" not in output
    assert "不能作为答案依据" in output["evidence_note"]
    assert [row["项目名称"] for row in output["table_preview_rows"]] == [
        "项目A",
        "项目B",
        "项目C",
    ]
    assert [row["_source_row"] for row in output["table_preview_rows"]] == [2, 3, 4]
    assert all(
        row["_source_table_id"] == "buildings:Sheet1"
        for row in output["table_preview_rows"]
    )


def test_explicit_aggregate_evidence_is_rejected() -> None:
    session = ExcelToolSession([_table()])
    output = session.run_pandas(
        """
result = df.groupby('省份').size().reset_index(name='数量')
evidence = result
"""
    )

    assert output["evidence_explicitly_provided"] is True
    assert output["evidence_source"] == "source_preview"
    # A preview is not evidence: it must not be offered under that name.
    assert "evidence_rows" not in output
    assert "不能作为答案依据" in output["evidence_note"]
    assert "数量" not in output["table_preview_rows"][0]
    assert output["table_preview_rows"][0]["项目名称"] == "项目A"
