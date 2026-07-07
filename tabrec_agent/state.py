from typing import TypedDict

from .schemas import (
    AgentError,
    ComputeResult,
    FinalAnswer,
    InputPayload,
    PandasCode,
    QuerySpec,
    TableIR,
    TableRegion,
    VerificationResult,
)


class AgentState(TypedDict, total=False):
    input: InputPayload
    table_regions: list[TableRegion]
    tables: list[TableIR]
    query_spec: QuerySpec
    pandas_code: PandasCode
    compute_result: ComputeResult
    verification: VerificationResult
    final_answer: FinalAnswer
    errors: list[AgentError]
    retry_count: dict[str, int]
