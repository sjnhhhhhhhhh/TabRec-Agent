from tabrec_agent.schemas import RetrievalHit, TableCard, TableIR
from tabrec_agent.state import AgentState


def retrieve_tables(state: AgentState) -> dict:
    input_payload = state["input"]
    retrieval_query = input_payload.contextual_query()
    if input_payload.oracle_workbook_paths:
        from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter

        result = MiMoRAGAdapter().load_oracle_workbooks(
            retrieval_query,
            input_payload.oracle_workbook_paths,
            max_tables=max(input_payload.top_k, 8),
        )
        return {
            "retrieval_hits": result.hits,
            "retrieved_table_cards": result.cards,
            "retrieved_tables": result.tables,
        }
    if input_payload.index_name.startswith("mock"):
        return _mock_retrieval("mock index requested")

    try:
        from tabrec_agent.integrations.mimo_rag import search_mimo_rag

        result = search_mimo_rag(retrieval_query, top_k=input_payload.top_k)
        if result.hits:
            return {
                "retrieval_hits": result.hits,
                "retrieved_table_cards": result.cards,
                "retrieved_tables": result.tables,
            }
    except Exception as error:  # noqa: BLE001
        fallback_reason = f"V2 RAG adapter failed, using mock retrieval: {error}"
    else:
        fallback_reason = "V2 RAG adapter found no hit, using mock retrieval."

    return _mock_retrieval(fallback_reason)


def _mock_retrieval(reason: str) -> dict:
    table_id = "table_revenue_001"
    return {
        "retrieval_hits": [
            RetrievalHit(
                table_id=table_id,
                score=0.92,
                reason=reason,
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
