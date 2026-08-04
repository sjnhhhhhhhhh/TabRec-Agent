from tabrec_agent.schemas import RAGContext
from tabrec_agent.state import AgentState


def build_rag_context(state: AgentState) -> dict:
    # TODO(B): Tune the context format after A/C agree on what the subagent needs.
    input_payload = state["input"]
    contextual_query = input_payload.contextual_query()
    cards = state.get("retrieved_table_cards", [])

    parts: list[str] = [f"User query: {contextual_query}", "Retrieved tables:"]
    for card in cards:
        parts.append(
            "\n".join(
                [
                    f"- table_id: {card.table_id}",
                    f"  sheet: {card.sheet_name}",
                    f"  title: {card.title or 'unknown'}",
                    f"  columns: {', '.join(card.columns)}",
                    f"  summary: {card.summary}",
                    f"  sample_rows: {card.sample_rows[:3]}",
                ]
            )
        )

    return {
        "rag_context": RAGContext(
            query=contextual_query,
            hits=state.get("retrieval_hits", []),
            table_cards=cards,
            context_text="\n".join(parts),
        )
    }
