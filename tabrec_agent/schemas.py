from typing import Any, Literal

from pydantic import BaseModel, Field


class InputPayload(BaseModel):
    user_query: str
    top_k: int = 3
    index_name: str = "default"


class MainAgentConfig(BaseModel):
    max_retries: int = 2
    compute_max_steps: int = 6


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


class RAGContext(BaseModel):
    query: str
    hits: list[RetrievalHit]
    table_cards: list[TableCard]
    context_text: str


class QuerySpec(BaseModel):
    metric: str | None = None
    operation: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    target_period: str | None = None
    baseline_period: str | None = None
    output_format: str = "text"
    target_table_ids: list[str] = Field(default_factory=list)


class ComputeAgentRequest(BaseModel):
    user_query: str
    rag_context: RAGContext
    tables: list[TableIR]
    max_steps: int = 6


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
    retry_target: Literal["none", "retrieve_tables", "call_compute_agent"] = "none"


class FinalAnswer(BaseModel):
    answer: str
    confidence: float
    citations: list[CellCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AgentError(BaseModel):
    node: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
