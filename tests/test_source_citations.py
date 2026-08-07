"""Citations must name the table a row really came from, and never be invented."""

from tabrec_agent.nodes.langchain_react import _source_citations, verify_langchain_react
from tabrec_agent.schemas import (
    ComputeResult,
    CellCitation,
    MainAgentConfig,
    TableIR,
    ToolObservation,
)


def _table(index: int, data_start_row: int = 2) -> TableIR:
    return TableIR(
        table_id=f"wb::sheet{index}::A1:B9",
        workbook_id="/tmp/wb.xlsx",
        sheet_id=f"wb::sheet{index}",
        sheet_name=f"sheet{index}",
        cell_range="A1:B9",
        columns=["城市", "投资"],
        rows=[{"城市": "上海", "投资": 120}],
        metadata={"data_start_row": data_start_row},
    )


def _pandas_observation(rows: list[dict], evidence_source: str = "explicit_source_rows"):
    return ToolObservation(
        tool_name="run_pandas_sandbox",
        success=True,
        message="ok",
        data={"success": True, "evidence_rows": rows, "evidence_source": evidence_source},
    )


def test_citation_names_the_table_the_row_came_from():
    tables = [_table(0), _table(1), _table(2)]
    observation = _pandas_observation(
        [{"_source_table_id": tables[2].table_id, "_source_row": 7, "投资": 120}]
    )

    cited = _source_citations(tables, [observation])

    # The old code attributed every row to tables[0].
    assert cited == [CellCitation(table_id=tables[2].table_id, row=7)]


def test_rows_from_several_tables_are_all_attributed_correctly():
    tables = [_table(0), _table(1)]
    observation = _pandas_observation(
        [
            {"_source_table_id": tables[0].table_id, "_source_row": 3},
            {"_source_table_id": tables[1].table_id, "_source_row": 4},
            {"_source_table_id": tables[0].table_id, "_source_row": 3},
        ]
    )

    cited = _source_citations(tables, [observation])

    assert [(item.table_id, item.row) for item in cited] == [
        (tables[0].table_id, 3),
        (tables[1].table_id, 4),
    ]


def test_no_traceable_row_produces_no_citation():
    tables = [_table(0), _table(1), _table(2)]
    observation = ToolObservation(
        tool_name="inspect_table",
        success=True,
        message="ok",
        data={"success": True, "rows": [{"城市": "上海"}]},
    )

    # The old code emitted one placeholder citation per candidate table.
    assert _source_citations(tables, [observation]) == []


def test_failed_observations_are_not_cited():
    tables = [_table(0)]
    observation = ToolObservation(
        tool_name="run_pandas_sandbox",
        success=False,
        message="boom",
        data={
            "success": False,
            "evidence_rows": [
                {"_source_table_id": tables[0].table_id, "_source_row": 3}
            ],
        },
    )

    assert _source_citations(tables, [observation]) == []


def test_source_preview_rows_do_not_count_as_evidence():
    tables = [_table(0)]
    observation = _pandas_observation(
        [{"_source_table_id": tables[0].table_id, "_source_row": 2}],
        evidence_source="source_preview",
    )

    assert _source_citations(tables, [observation]) == []


def test_unknown_table_ids_are_dropped():
    tables = [_table(0)]
    observation = _pandas_observation(
        [{"_source_table_id": "some::other::table", "_source_row": 3}]
    )

    assert _source_citations(tables, [observation]) == []


def test_search_matches_are_cited_at_their_excel_row():
    tables = [_table(0, data_start_row=5)]
    observation = ToolObservation(
        tool_name="search_rows",
        success=True,
        message="ok",
        data={"success": True, "table": "table_0", "matches": [{"row": 3, "城市": "上海"}]},
    )

    cited = _source_citations(tables, [observation])

    # row 3 of the parsed body sits at Excel row 5 + 3.
    assert cited == [CellCitation(table_id=tables[0].table_id, row=8)]


def test_derive_dimension_rows_are_cited():
    tables = [_table(0)]
    observation = ToolObservation(
        tool_name="derive_dimension",
        success=True,
        message="ok",
        data={
            "success": True,
            "rows": [{"_source_table_id": tables[0].table_id, "_source_row": 6}],
        },
    )

    assert _source_citations(tables, [observation]) == [
        CellCitation(table_id=tables[0].table_id, row=6)
    ]


def _verify_state(citations: list[CellCitation], config: MainAgentConfig) -> dict:
    return {
        "compute_result": ComputeResult(
            value="上海", success=True, cited_cells=citations
        ),
        "config": config,
        "task_route": None,
        "tool_observations": [
            ToolObservation(tool_name="run_pandas_sandbox", success=True, message="ok")
        ],
    }


def test_verify_rejects_an_answer_with_no_traceable_citation():
    verification = verify_langchain_react(
        _verify_state([], MainAgentConfig())
    )["verification"]

    assert verification.passed is False
    assert verification.retry_target == "react_loop"
    assert "cites no source row" in verification.reason


def test_verify_accepts_a_traceable_citation():
    verification = verify_langchain_react(
        _verify_state([CellCitation(table_id="t", row=3)], MainAgentConfig())
    )["verification"]

    assert verification.passed is True


def test_citation_requirement_can_be_disabled_for_comparison_runs():
    verification = verify_langchain_react(
        _verify_state([], MainAgentConfig(require_source_citations=False))
    )["verification"]

    assert verification.passed is True


def test_citations_reach_the_frontend_payload():
    """These never left the graph, so the UI invented its own from chunk ids."""
    from backend import _citation_payload
    from tabrec_agent.schemas import FinalAnswer

    table = _table(0)
    payload = _citation_payload(
        {
            "final_answer": FinalAnswer(
                answer="上海",
                confidence=0.9,
                citations=[CellCitation(table_id=table.table_id, row=7, column="投资")],
            ),
            "retrieved_tables": [table],
        }
    )

    assert payload == [
        {
            "table_id": table.table_id,
            "workbook": "wb.xlsx",
            "sheet": "sheet0",
            "row": 7,
            "column": "投资",
            "value": None,
        }
    ]


def test_citation_payload_falls_back_to_the_compute_result():
    from backend import _citation_payload
    from tabrec_agent.schemas import ComputeResult

    table = _table(0)
    payload = _citation_payload(
        {
            "compute_result": ComputeResult(
                success=True,
                cited_cells=[CellCitation(table_id=table.table_id, row=3)],
            ),
            "retrieved_tables": [table],
        }
    )

    assert payload[0]["row"] == 3
    assert payload[0]["sheet"] == "sheet0"
