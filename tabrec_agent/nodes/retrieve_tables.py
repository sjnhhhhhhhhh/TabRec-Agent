from tabrec_agent.schemas import RetrievalHit, TableCard, TableIR
from tabrec_agent.state import AgentState


def retrieve_tables(state: AgentState) -> dict:
    # TODO(A): Replace this mock with vector/keyword retrieval over table index.
    table_id = "table_revenue_001"
    return {
        "retrieval_hits": [
            RetrievalHit(
                table_id=table_id,
                score=0.92,
                reason="mock hit: query mentions revenue growth",
            )
        ],
        "retrieved_table_cards": [
            TableCard(
                table_id=table_id,
                workbook_id="workbook_mock",
                sheet_name="Revenue",
                title="Annual Revenue",
                columns=["year", "revenue"],
                summary="Annual revenue by year. Useful for growth-rate questions.",
                keywords=["revenue", "year", "growth"],
                sample_rows=[
                    {"year": "2023", "revenue": 100},
                    {"year": "2024", "revenue": 130},
                ],
                time_range="2023-2024",
                unit_notes="mock unit",
                embedding_text=(
                    "Annual Revenue table with columns year and revenue. "
                    "Contains 2023 revenue 100 and 2024 revenue 130."
                ),
            )
        ],
        "retrieved_tables": [
            TableIR(
                table_id=table_id,
                workbook_id="workbook_mock",
                sheet_id="sheet_mock_revenue",
                sheet_name="Revenue",
                cell_range="A1:B3",
                title="Annual Revenue",
                columns=["year", "revenue"],
                rows=[
                    {"year": "2023", "revenue": 100},
                    {"year": "2024", "revenue": 130},
                ],
                confidence=1.0,
            )
        ],
    }
