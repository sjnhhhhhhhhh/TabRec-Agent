from typing import Any, Literal

from pydantic import BaseModel, Field


class InputPayload(BaseModel):
    file_path: str
    file_type: Literal["pdf", "image", "excel", "csv"]
    user_query: str


class TableRegion(BaseModel):
    table_id: str
    page: int
    bbox: list[float]
    confidence: float


class CellCitation(BaseModel):
    table_id: str
    row: int | None = None
    column: str | None = None
    value: Any | None = None


class TableIR(BaseModel):
    table_id: str
    title: str | None = None
    columns: list[str]
    rows: list[dict[str, Any]]
    source_region: TableRegion
    confidence: float


class QuerySpec(BaseModel):
    metric: str
    operation: str
    filters: dict[str, Any] = Field(default_factory=dict)
    target_period: str | None = None
    baseline_period: str | None = None
    output_format: str = "text"


class PandasCode(BaseModel):
    code: str
    target_table_ids: list[str]
    explanation: str


class ComputeResult(BaseModel):
    value: float | str | None = None
    unit: str | None = None
    intermediate_steps: list[str] = Field(default_factory=list)
    cited_cells: list[CellCitation] = Field(default_factory=list)
    success: bool
    error: str | None = None


class VerificationResult(BaseModel):
    passed: bool
    reason: str
    retry_target: Literal["none", "extract_table", "generate_pandas"] = "none"


class FinalAnswer(BaseModel):
    answer: str
    confidence: float
    citations: list[CellCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AgentError(BaseModel):
    node: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
