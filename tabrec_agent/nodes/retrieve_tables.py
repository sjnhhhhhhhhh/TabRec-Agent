from pathlib import Path

from tabrec_agent.schemas import RetrievalHit, TableCard, TableIR
from tabrec_agent.state import AgentState

from .resolve_follow_up import selected_conversation_context


def retrieve_tables(state: AgentState) -> dict:
    input_payload = state["input"]
    decision = state.get("follow_up_decision")
    retrieval_query = (
        decision.rewritten_query
        if decision and decision.rewritten_query
        else input_payload.user_query
    )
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

        context = selected_conversation_context(state)
        if context and decision and decision.mode == "continue_source":
            reused = _load_conversation_source(
                retrieval_query,
                context,
                top_k=input_payload.top_k,
            )
            if reused["retrieval_hits"]:
                return reused

        config = state.get("config")
        result = search_mimo_rag(
            retrieval_query,
            top_k=input_payload.top_k,
            timeout_seconds=(
                config.retrieval_timeout_seconds if config is not None else None
            ),
        )
        if context and decision and decision.mode == "extend_source":
            previous = _load_conversation_source(
                retrieval_query,
                context,
                top_k=input_payload.top_k,
            )
            result = _merge_search_results(previous, result, input_payload.top_k)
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


def _load_conversation_source(
    query: str,
    context: object,
    *,
    top_k: int,
) -> dict:
    from tabrec_agent.integrations.mimo_rag import (
        MiMoRAGAdapter,
        _basename,
        _card_from_chunk,
        _table_id,
    )

    adapter = MiMoRAGAdapter()
    raw_path = str(getattr(context, "workbook_path", "") or "")
    path = Path(raw_path).expanduser()
    if not path.exists():
        resolved = adapter._resolve_workbook_path(raw_path)  # noqa: SLF001
        path = resolved if resolved is not None else path
    if not path.exists() or path.suffix.lower() not in {".xlsx", ".xls", ".csv"}:
        return {
            "retrieval_hits": [],
            "retrieved_table_cards": [],
            "retrieved_tables": [],
        }

    previous_table_id = str(getattr(context, "table_id", "") or "")
    preferred_sheet = str(getattr(context, "sheet_name", "") or "")
    if previous_table_id and adapter.available:
        exact_chunk = next(
            (
                chunk
                for chunk in adapter._load_chunks()  # noqa: SLF001
                if _basename(str(chunk.get("workbook_path") or "")) == path.name
                and (
                    not preferred_sheet
                    or str(chunk.get("sheet_name") or "") == preferred_sheet
                )
                and _table_id(
                    str(chunk.get("workbook_path") or ""),
                    str(chunk.get("sheet_name") or ""),
                    chunk,
                )
                == previous_table_id
            ),
            None,
        )
        if exact_chunk is not None:
            table = adapter._load_table_ir(  # noqa: SLF001
                table_id=previous_table_id,
                workbook_path=str(path.resolve()),
                resolved_path=path.resolve(),
                sheet_name=str(exact_chunk.get("sheet_name") or preferred_sheet),
                chunk=exact_chunk,
            )
            card = _card_from_chunk(table, exact_chunk, 1.0)
            return {
                "retrieval_hits": [
                    RetrievalHit(
                        table_id=table.table_id,
                        score=1.0,
                        reason=(
                            "Restored the exact workbook, sheet and indexed chunk "
                            "from the previous turn."
                        ),
                    )
                ],
                "retrieved_table_cards": [card],
                "retrieved_tables": [table],
            }

    result = adapter.load_oracle_workbooks(
        query,
        [str(path.resolve())],
        max_tables=max(top_k, 8),
    )
    indices = list(range(len(result.tables)))
    matching = [
        index
        for index, table in enumerate(result.tables)
        if preferred_sheet and table.sheet_name == preferred_sheet
    ]
    if matching:
        indices = matching
    indices = indices[:top_k]
    return {
        "retrieval_hits": [
            result.hits[index].model_copy(
                update={
                    "score": max(float(result.hits[index].score), 1.0),
                    "reason": "Reused the previous turn's structured workbook context.",
                }
            )
            for index in indices
        ],
        "retrieved_table_cards": [result.cards[index] for index in indices],
        "retrieved_tables": [result.tables[index] for index in indices],
    }


def _merge_search_results(previous: dict, current: object, top_k: int):
    from tabrec_agent.integrations.mimo_rag import RAGSearchResult

    triples = [
        *zip(
            previous["retrieval_hits"],
            previous["retrieved_table_cards"],
            previous["retrieved_tables"],
        ),
        *zip(current.hits, current.cards, current.tables),
    ]
    selected = []
    seen = set()
    for hit, card, table in triples:
        key = (str(table.workbook_id), str(table.sheet_name))
        if key in seen:
            continue
        seen.add(key)
        selected.append((hit, card, table))
        if len(selected) >= max(top_k, 3):
            break
    return RAGSearchResult(
        hits=[item[0] for item in selected],
        cards=[item[1] for item in selected],
        tables=[item[2] for item in selected],
    )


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
