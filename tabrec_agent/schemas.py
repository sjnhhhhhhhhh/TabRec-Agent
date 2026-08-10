from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationTurnContext(BaseModel):
    question: str
    answer_summary: str = ""
    workbook_path: str = ""
    sheet_name: str = ""
    table_id: str = ""
    operation: str = ""
    query_spec: dict[str, Any] = Field(default_factory=dict)
    evidence_range: list[int] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)


class FollowUpDecision(BaseModel):
    mode: Literal["continue_source", "extend_source", "new_task"] = "new_task"
    rewritten_query: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    source_context_index: int | None = None


class InputPayload(BaseModel):
    user_query: str
    react_engine: Literal["legacy", "langchain"] | None = None
    top_k: int = 3
    index_name: str = "default"
    oracle_workbook_paths: list[str] = Field(default_factory=list)
    benchmark_id: str | None = None
    conversation_id: str | None = None
    conversation_history: list[ConversationMessage] = Field(default_factory=list)
    conversation_contexts: list[ConversationTurnContext] = Field(default_factory=list)
    resolved_user_query: str | None = None

    def contextual_query(self, max_messages: int = 6) -> str:
        """Return the current question with bounded history for LLM-facing nodes."""

        history = self.conversation_history[-max_messages:]
        current_query = self.resolved_user_query or self.user_query
        if not history:
            return current_query
        lines = [
            "当前问题（只回答这一问）：" + self.user_query,
        ]
        if self.resolved_user_query and self.resolved_user_query != self.user_query:
            lines.extend(
                [
                    "已结合会话任务记忆改写为：" + self.resolved_user_query,
                ]
            )
        lines.extend([
            "",
            "同一会话的历史，仅用于理解指代、省略条件和追问：",
        ])
        for message in history:
            label = "用户" if message.role == "user" else "助手"
            lines.append(f"{label}：{message.content}")
        return "\n".join(lines)


class MainAgentConfig(BaseModel):
    react_engine: Literal["legacy", "langchain"] = "legacy"
    max_retries: int = 2
    react_max_steps: int = 8
    # Steps inside one attempt restart on every retry, so a run-wide ceiling keeps
    # the legacy/direct ReAct graph under graph_recursion_limit. Planned Pro runs
    # have a separate budget because one stage contains a complete inner ReAct run.
    react_total_max_steps: int = Field(default=12, ge=1, le=200)
    output_review_max_steps: int = 2
    compute_max_steps: int = 6
    planner_provider: Literal["auto", "dashscope", "rule"] = "auto"
    planner_model: str = "qwen-plus"
    follow_up_router_model: str = "qwen-turbo"
    planner_timeout_seconds: int = 35
    planner_max_retries: int = 1
    # Per-call timeouts bound one socket read; this bounds the whole run. Without
    # it a planned Pro run can hold a connection open for the product of every
    # per-call timeout. None disables the budget (benchmarks and offline batches).
    request_deadline_seconds: float | None = Field(default=180.0, ge=10.0)
    # The retriever is the algorithm team's cloud BGE-M3 behind a third-party
    # package we do not control, so the ceiling has to live on our side.
    retrieval_timeout_seconds: float = Field(default=25.0, ge=1.0, le=120.0)
    graph_recursion_limit: int = Field(default=80, ge=10, le=1000)
    llm_max_calls_per_run: int | None = Field(default=None, ge=1)
    exploration_confidence_threshold: float = 0.6
    enable_spreadsheet_explorer: bool = True
    explorer_max_steps: int = Field(default=3, ge=1, le=8)
    explorer_render_max_calls: int = Field(default=1, ge=0, le=3)
    explorer_model: str = "qwen-plus"
    vision_model: str = "qwen-vl-plus"
    enable_visual_exploration: bool = True
    enable_llm_synthesis: bool = True
    enable_llm_review: bool = True
    enable_retrieval_disambiguation: bool = True
    retrieval_disambiguation_strategy: Literal["model", "score", "off"] = "model"
    retrieval_disambiguation_score_ratio: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
    )
    retrieval_disambiguation_max_candidates: int = Field(default=3, ge=2, le=5)
    max_user_interventions: int = Field(default=1, ge=0, le=3)
    max_source_explorations: int = Field(default=1, ge=0, le=3)
    source_selector_model: str = "qwen-turbo"
    source_selector_max_steps: int = Field(default=2, ge=1, le=4)
    enable_pandas_sandbox: bool = True
    pandas_sandbox_timeout_seconds: float = Field(default=8.0, ge=1.0, le=30.0)
    require_source_citations: bool = True
    react_keep_history_on_retry: bool = True
    # Tool output enters the message history and is re-sent on every later step,
    # so its size is paid once per remaining step of the run.
    tool_preview_max_rows: int = Field(default=20, ge=1, le=200)
    tool_evidence_max_rows: int = Field(default=30, ge=1, le=200)
    react_history_max_chars: int = Field(default=60000, ge=2000, le=400000)
    react_history_tool_content_limit: int = Field(default=4000, ge=500, le=20000)
    pro_hierarchical_plan_enabled: bool = True
    pro_plan_model: str = "qwen-plus"
    pro_plan_max_stages: int = Field(default=6, ge=1, le=12)
    pro_plan_max_revisions: int = Field(default=3, ge=0, le=8)
    pro_max_stage_runs: int = Field(default=6, ge=1, le=24)


class WorkbookMeta(BaseModel):
    workbook_id: str
    file_path: str
    file_name: str


class SheetMeta(BaseModel):
    workbook_id: str
    sheet_id: str
    sheet_name: str


class ExcelTableRegion(BaseModel):
    table_id: str
    workbook_id: str
    sheet_id: str
    sheet_name: str
    cell_range: str


class TableIR(BaseModel):
    table_id: str
    workbook_id: str
    sheet_id: str
    sheet_name: str
    cell_range: str
    title: str | None = None
    columns: list[str]
    rows: list[dict[str, Any]]
    confidence: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TableCard(BaseModel):
    table_id: str
    workbook_id: str
    sheet_name: str
    title: str | None = None
    columns: list[str]
    summary: str
    keywords: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    time_range: str | None = None
    unit_notes: str | None = None
    embedding_text: str


class RetrievalHit(BaseModel):
    table_id: str
    score: float
    reason: str | None = None


class TableSelectionCandidate(BaseModel):
    table_id: str
    workbook_id: str
    sheet_name: str
    title: str | None = None
    score: float
    summary: str = ""
    columns: list[str] = Field(default_factory=list)


class CandidateInspection(BaseModel):
    table_id: str
    workbook_id: str
    sheet_name: str
    title: str | None = None
    retrieval_rank: int
    retrieval_score: float
    row_count: int
    cell_range: str = ""
    columns: list[str] = Field(default_factory=list)
    summary: str = ""
    time_range: str | None = None
    unit_notes: str | None = None
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    matched_rows: list[dict[str, Any]] = Field(default_factory=list)
    matched_terms: list[str] = Field(default_factory=list)
    parser_issues: list[str] = Field(default_factory=list)
    content_fingerprint: str = ""
    duplicate_candidate_ids: list[str] = Field(default_factory=list)


class SourceRejection(BaseModel):
    table_id: str
    reason: str


class SourceDecision(BaseModel):
    action: Literal["select", "ask_user"]
    selected_table_id: str | None = None
    reason: str = ""
    supporting_evidence: list[str] = Field(default_factory=list)
    rejected_candidates: list[SourceRejection] = Field(default_factory=list)
    candidate_table_ids: list[str] = Field(default_factory=list)
    question: str = ""
    selector: str = "langchain_react"


class RetrievalDisambiguation(BaseModel):
    required: bool = False
    reason: str = ""
    score_ratio: float | None = None
    candidates: list[TableSelectionCandidate] = Field(default_factory=list)
    selected_table_id: str | None = None
    resolution: Literal["not_needed", "user_selected", "agent_continue"] = "not_needed"


class RAGContext(BaseModel):
    query: str
    hits: list[RetrievalHit]
    table_cards: list[TableCard]
    context_text: str


class DataFrameDeriveStep(BaseModel):
    type: Literal["derive"] = "derive"
    output_column: str = Field(min_length=1)
    operator: Literal[
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "add",
        "subtract",
        "multiply",
        "divide",
        "is_null",
        "not_null",
    ]
    left_column: str = Field(min_length=1)
    right_column: str | None = None
    value: Any | None = None
    normalize: Literal["auto", "text", "number", "date", "exact"] = "auto"


class DataFrameFilterStep(BaseModel):
    type: Literal["filter"] = "filter"
    column: str = Field(min_length=1)
    operator: Literal[
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "in",
        "truthy",
        "falsy",
    ]
    right_column: str | None = None
    value: Any | None = None
    normalize: Literal["auto", "text", "number", "date", "exact"] = "auto"


class DataFrameRankStep(BaseModel):
    type: Literal["rank"] = "rank"
    by: str = Field(min_length=1)
    order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=1, ge=1, le=100)
    keep_ties: bool = True
    normalize: Literal["auto", "text", "number", "date", "exact"] = "auto"


class DataFrameMetric(BaseModel):
    name: str = Field(min_length=1)
    operator: Literal["count", "sum", "mean", "min", "max", "nunique"]
    column: str | None = None
    unit: Literal["number", "count", "ratio", "percent"] = "number"


class DataFrameAggregateStep(BaseModel):
    type: Literal["aggregate"] = "aggregate"
    metrics: list[DataFrameMetric] = Field(min_length=1)
    group_by: list[str] = Field(default_factory=list)


class DataFrameSelectStep(BaseModel):
    type: Literal["select"] = "select"
    columns: list[str] = Field(min_length=1)
    distinct: bool = True
    limit: int = Field(default=20, ge=1, le=100)


DataFrameStep = Annotated[
    DataFrameDeriveStep
    | DataFrameFilterStep
    | DataFrameRankStep
    | DataFrameAggregateStep
    | DataFrameSelectStep,
    Field(discriminator="type"),
]


class QuerySpec(BaseModel):
    metric: str | None = None
    operation: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    filter_conditions: list[dict[str, Any]] = Field(default_factory=list)
    target_table_index: int = 0
    target_table_indices: list[int] = Field(default_factory=list)
    combine_mode: Literal["single", "union"] = "single"
    x_column: str | None = None
    y_column: str | None = None
    value_column: str | None = None
    answer_columns: list[str] = Field(default_factory=list)
    group_by: str | None = None
    analysis_type: Literal[
        "relationship",
        "summary",
        "auto",
    ] = "auto"
    analysis_columns: list[str] = Field(default_factory=list)
    analysis_target_column: str | None = None
    significance_level: float = Field(default=0.05, gt=0.0, lt=1.0)
    aggregation: Literal[
        "sum",
        "mean",
        "median",
        "count",
        "max",
        "min",
        "growth",
        "difference",
        "ratio",
        "none",
    ] = "none"
    dataframe_steps: list[DataFrameStep] = Field(default_factory=list)
    execution_strategy: Literal["structured", "pandas_sandbox"] = "structured"
    pandas_code: str = ""
    sort_by: str | None = None
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=20, ge=1, le=100)
    chart_type: Literal[
        "bar",
        "line",
        "scatter",
        "radar",
        "pie",
        "doughnut",
        "table",
    ] = "bar"
    chart_title: str | None = None
    x_axis_label: str | None = None
    y_axis_label: str | None = None
    target_period: str | None = None
    baseline_period: str | None = None
    output_format: str = "text"
    target_table_ids: list[str] = Field(default_factory=list)
    source_action: Literal[
        "use_table",
        "explore_table",
        "ask_user_select_table",
        "clarify_query",
    ] = "use_table"
    source_question: str = ""
    source_candidate_table_ids: list[str] = Field(default_factory=list)
    answer_instruction: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    planner_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    structural_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_checks: dict[str, bool] = Field(default_factory=dict)
    validation_issues: list[str] = Field(default_factory=list)
    reason: str = ""
    planner: str = "rule"


class TaskPlanStep(BaseModel):
    step_id: str
    description: str
    action_type: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    status: Literal["pending", "in_progress", "completed", "blocked"] = "pending"
    tool_name: str | None = None
    observation: str = ""


class IterativeTaskPlan(BaseModel):
    goal: str
    result_contract: str = ""
    facts: list[str] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    steps: list[TaskPlanStep] = Field(default_factory=list)
    iteration: int = Field(default=0, ge=0)
    status: Literal["active", "completed", "blocked"] = "active"


class PlanStageReport(BaseModel):
    step_id: str
    status: Literal["completed", "blocked"]
    summary: str = ""
    verified_facts: list[str] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    next_step_suggestion: str = ""
    answer: str = ""


class ComputeAgentRequest(BaseModel):
    user_query: str
    rag_context: RAGContext
    tables: list[TableIR]
    max_steps: int = 6


class TaskRoute(BaseModel):
    operation: Literal[
        "lookup",
        "calculate",
        "visualize",
        "compare",
        "summarize",
        "analyze",
        "clarify",
    ]
    confidence: float = 0.0
    reason: str = ""
    needs_chart: bool = False
    needs_calculation: bool = False


class ReActAction(BaseModel):
    tool_name: Literal[
        "inspect_table",
        "search_cells",
        "inspect_region",
        "profile_grid",
        "render_region",
        "visual_inspect",
        "derive_dimension",
        "replan",
        "execute_table_plan",
        "run_calculation",
        "run_pandas_sandbox",
        "generate_chart",
        "profile_table",
        "analyze_relationship",
        "build_summary_evidence",
        "ask_user_select_table",
        "ask_clarification",
        "finish",
    ]
    rationale: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolObservation(BaseModel):
    tool_name: str
    success: bool
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class ExplorerAction(BaseModel):
    tool_name: Literal[
        "inspect_region",
        "profile_grid",
        "search_cells",
        "render_region",
        "visual_inspect",
        "finish",
    ]
    rationale: str
    args: dict[str, Any] = Field(default_factory=dict)


class ExplorerObservation(BaseModel):
    tool_name: str
    success: bool
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class ExplorationRequest(BaseModel):
    user_query: str
    candidate_tables: list[TableIR]
    current_query_spec: QuerySpec | None = None
    parser_issues: list[str] = Field(default_factory=list)
    validation_issues: list[str] = Field(default_factory=list)
    previous_observations: list[ToolObservation] = Field(default_factory=list)
    repair_feedback: str = ""


class ExplorationReport(BaseModel):
    status: Literal["resolved", "clarify", "unresolved"]
    recommended_action: Literal["keep_plan", "replan", "clarify"]
    target_table_indices: list[int] = Field(default_factory=list)
    suggested_header_plan: dict[str, Any] | None = None
    suggested_query_spec_patch: dict[str, Any] = Field(default_factory=dict)
    premise_conflict: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    used_visual_inspection: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class CellCitation(BaseModel):
    table_id: str
    row: int | None = None
    column: str | None = None
    value: Any | None = None


class AgentTraceStep(BaseModel):
    step: int
    thought: str
    action: str | None = None
    observation: str | None = None


class ComputeResult(BaseModel):
    value: float | str | None = None
    unit: str | None = None
    intermediate_steps: list[str] = Field(default_factory=list)
    cited_cells: list[CellCitation] = Field(default_factory=list)
    success: bool
    error: str | None = None
    trace: list[AgentTraceStep] = Field(default_factory=list)


class VerificationResult(BaseModel):
    passed: bool
    reason: str
    retry_target: Literal["none", "retrieve_tables", "react_loop", "call_compute_agent"] = "none"


class ArtifactReview(BaseModel):
    passed: bool
    reason: str
    issues: list[str] = Field(default_factory=list)
    repair_target: Literal[
        "none",
        "answer",
        "evidence",
        "chart",
        "plan",
        "explore",
    ] = "none"
    reviewer: str = "rules"


class FinalAnswer(BaseModel):
    answer: str
    confidence: float
    citations: list[CellCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AgentError(BaseModel):
    node: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
