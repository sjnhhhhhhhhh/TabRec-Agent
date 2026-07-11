from typing import TypedDict

from .schemas import (
    AgentError,
    ComputeAgentRequest,
    ComputeResult,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    RAGContext,
    RetrievalHit,
    TableCard,
    TableIR,
    VerificationResult,
)


class AgentState(TypedDict, total=False):
    input: InputPayload
    config: MainAgentConfig
    retrieval_hits: list[RetrievalHit]
    retrieved_table_cards: list[TableCard]
    retrieved_tables: list[TableIR]
    rag_context: RAGContext
    compute_agent_request: ComputeAgentRequest
    query_spec: QuerySpec
    compute_result: ComputeResult
    verification: VerificationResult
    final_answer: FinalAnswer
    errors: list[AgentError]
    retry_count: dict[str, int]
    route_history: list[str]
