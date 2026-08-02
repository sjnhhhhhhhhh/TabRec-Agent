from typing import Any, TypedDict

from .schemas import (
    AgentError,
    ArtifactReview,
    ComputeAgentRequest,
    ComputeResult,
    FollowUpDecision,
    ExplorationReport,
    ExplorerObservation,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    RAGContext,
    ReActAction,
    RetrievalDisambiguation,
    RetrievalHit,
    TableCard,
    TableIR,
    TaskContract,
    TaskRoute,
    ToolObservation,
    VerificationResult,
)


class AgentState(TypedDict, total=False):
    input: InputPayload
    follow_up_decision: FollowUpDecision
    config: MainAgentConfig
    retrieval_hits: list[RetrievalHit]
    retrieved_table_cards: list[TableCard]
    retrieved_tables: list[TableIR]
    retrieval_disambiguation: RetrievalDisambiguation
    pending_disambiguation: dict[str, Any]
    user_intervention_count: int
    rag_context: RAGContext
    task_route: TaskRoute
    task_contract: TaskContract
    react_step: int
    pending_action: ReActAction
    tool_observations: list[ToolObservation]
    sandbox_attempts: list[dict[str, Any]]
    explorer_observations: list[ExplorerObservation]
    exploration_report: ExplorationReport
    compute_agent_request: ComputeAgentRequest
    query_spec: QuerySpec
    compute_result: ComputeResult
    verification: VerificationResult
    artifact_review: ArtifactReview
    review_step: int
    repair_feedback: str
    final_answer: FinalAnswer
    errors: list[AgentError]
    retry_count: dict[str, int]
    route_history: list[str]
