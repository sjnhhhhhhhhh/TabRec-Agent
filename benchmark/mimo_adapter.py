from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tabrec_agent.schemas import InputPayload


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATION_SET = (
    PROJECT_ROOT
    / "benchmark"
    / "validation"
    / "mimo_non_edit_15_per_type"
    / "all.jsonl"
)


class MiMoCase(BaseModel):
    validation_id: str
    language: str
    category: str
    question: str
    resolved_spreadsheet_paths: list[str]
    answer: str | None = None
    output_file_list: list[str] = Field(default_factory=list)
    source_problems_path: str = ""
    source_line: int | None = None
    spreadsheet_list: list[str] = Field(default_factory=list)
    meta_operation_list: list[str] = Field(default_factory=list)
    table_type: str = ""
    table_difficulty: str = ""
    question_difficulty: float | None = None


def load_cases(
    dataset_path: Path = DEFAULT_VALIDATION_SET,
    *,
    categories: set[str] | None = None,
    languages: set[str] | None = None,
    validation_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[MiMoCase]:
    cases = [
        MiMoCase.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if categories:
        normalized = {item.lower() for item in categories}
        cases = [case for case in cases if case.category.lower() in normalized]
    if languages:
        normalized = {item.lower() for item in languages}
        cases = [case for case in cases if case.language.lower() in normalized]
    if validation_ids:
        cases = [case for case in cases if case.validation_id in validation_ids]
    return cases[:limit] if limit is not None else cases


def resolve_workbook_paths(
    case: MiMoCase,
    project_root: Path = PROJECT_ROOT,
) -> list[Path]:
    paths = []
    for raw_path in case.resolved_spreadsheet_paths:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"{case.validation_id}: workbook does not exist: {path}"
            )
        paths.append(path)
    if not paths:
        raise ValueError(f"{case.validation_id}: no oracle workbook is configured")
    return paths


def resolve_reference_outputs(
    case: MiMoCase,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    source_path = Path(case.source_problems_path)
    source_dir = (
        (project_root / source_path).resolve().parent
        if not source_path.is_absolute()
        else source_path.resolve().parent
    )
    output = []
    for raw_path in case.output_file_list:
        path = Path(raw_path)
        if not path.is_absolute():
            path = source_dir / path
        output.append(str(path.resolve()))
    return output


def case_to_payload(case: MiMoCase) -> InputPayload:
    workbook_paths = [str(path) for path in resolve_workbook_paths(case)]
    return InputPayload(
        user_query=case.question,
        top_k=max(8, len(workbook_paths)),
        index_name="mimo_oracle",
        oracle_workbook_paths=workbook_paths,
        benchmark_id=case.validation_id,
    )


def build_prediction_record(
    case: MiMoCase,
    state: dict[str, Any],
    performance: dict[str, Any],
    *,
    include_trace: bool = False,
    trace_content_limit: int = 2000,
) -> dict[str, Any]:
    final_answer = state.get("final_answer")
    route = state.get("task_route")
    query_spec = state.get("query_spec")
    review = state.get("artifact_review")
    observations = state.get("tool_observations") or []
    chart_observation = next(
        (
            item
            for item in reversed(observations)
            if item.tool_name == "generate_chart" and item.success
        ),
        None,
    )
    tables = state.get("retrieved_tables") or []
    return {
        "validation_id": case.validation_id,
        "language": case.language,
        "category": case.category,
        "question": case.question,
        "gold_answer": case.answer,
        "reference_outputs": resolve_reference_outputs(case),
        "oracle_workbooks": [
            str(path) for path in resolve_workbook_paths(case)
        ],
        "candidate_answer": getattr(final_answer, "answer", ""),
        "operation": getattr(route, "operation", "unknown"),
        "query_spec": _dump(query_spec),
        "chart": _dump(chart_observation.data) if chart_observation else None,
        "artifact_review": _dump(review),
        "selected_tables": [
            {
                "workbook": table.workbook_id,
                "sheet": table.sheet_name,
                "table_id": table.table_id,
                "columns": table.columns,
            }
            for table in tables
        ],
        "route_history": state.get("route_history") or [],
        "react_engine": _react_engine(state),
        "tool_trace": (
            _tool_trace(state, trace_content_limit) if include_trace else None
        ),
        "errors": [_dump(item) for item in state.get("errors") or []],
        "performance": performance,
        "status": "completed",
        "metadata": {
            "table_type": case.table_type,
            "table_difficulty": case.table_difficulty,
            "question_difficulty": case.question_difficulty,
            "meta_operation_list": case.meta_operation_list,
        },
    }


def _react_engine(state: dict[str, Any]) -> str:
    """Record which engine produced the prediction.

    Without this every comparison has to reverse-engineer the engine from
    route_history prefixes.
    """
    return str(getattr(state.get("config"), "react_engine", "") or "unknown")


def _tool_trace(state: dict[str, Any], content_limit: int) -> list[dict[str, Any]]:
    """Return the per-step tool trace so a run can be inspected after the fact.

    The Pro engine keeps the full LangChain transcript, so its trace shows both
    the arguments the model chose and what came back. The legacy engine only
    keeps observations, so its trace is result-only.
    """
    if _react_engine(state) == "langchain":
        try:
            from tabrec_agent.langchain_baseline import serialize_tool_trace
        except ImportError:  # langchain is optional for legacy-only runs
            return []
        return serialize_tool_trace(
            state.get("react_messages") or [],
            content_limit=content_limit,
        )

    trace: list[dict[str, Any]] = []
    for observation in state.get("tool_observations") or []:
        content = json.dumps(observation.data, ensure_ascii=False, default=str)
        trace.append(
            {
                "kind": "tool_result",
                "name": observation.tool_name,
                "success": observation.success,
                "message": observation.message,
                "content": content[:content_limit],
                "truncated": len(content) > content_limit,
            }
        )
    return trace


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_dump(item) for item in value]
    if isinstance(value, dict):
        return {key: _dump(item) for key, item in value.items()}
    return value
