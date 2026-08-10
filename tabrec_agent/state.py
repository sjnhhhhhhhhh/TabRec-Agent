from typing import Any, Literal, TypedDict

from .schemas import (
    AgentError,
    ArtifactReview,
    CandidateInspection,
    ComputeAgentRequest,
    ComputeResult,
    FollowUpDecision,
    ExplorationReport,
    ExplorerObservation,
    FinalAnswer,
    InputPayload,
    IterativeTaskPlan,
    PlanStageReport,
    MainAgentConfig,
    QuerySpec,
    RAGContext,
    ReActAction,
    RetrievalDisambiguation,
    RetrievalHit,
    SourceDecision,
    TableCard,
    TableIR,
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
    candidate_inspections: list[CandidateInspection]
    source_decision: SourceDecision
    retrieval_disambiguation: RetrievalDisambiguation
    pending_disambiguation: dict[str, Any]
    user_intervention_count: int
    rag_context: RAGContext
    task_route: TaskRoute
    react_step: int
    react_total_steps: int
    repair_baseline_answer: FinalAnswer
    pending_action: ReActAction
    tool_observations: list[ToolObservation]
    explorer_observations: list[ExplorerObservation]
    exploration_report: ExplorationReport
    react_messages: list[Any]
    react_session_snapshot: dict[str, Any]
    compute_agent_request: ComputeAgentRequest
    query_spec: QuerySpec
    task_plan: IterativeTaskPlan
    pro_execution_mode: Literal["direct", "planned"]
    pro_stage_report: PlanStageReport
    pro_plan_revision_count: int
    pro_stage_runs: int
    compute_result: ComputeResult
    verification: VerificationResult
    artifact_review: ArtifactReview
    review_step: int
    repair_feedback: str
    final_answer: FinalAnswer
    errors: list[AgentError]
    retry_count: dict[str, int]
    route_history: list[str]
