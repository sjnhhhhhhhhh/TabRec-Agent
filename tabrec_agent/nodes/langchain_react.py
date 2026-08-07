from __future__ import annotations

from typing import Any

from tabrec_agent.langchain_baseline import run_langchain_agent_on_tables
from tabrec_agent.metrics import record_llm_call
from tabrec_agent.schemas import (
    AgentError,
    AgentTraceStep,
    CellCitation,
    ComputeResult,
    FinalAnswer,
    ToolObservation,
    VerificationResult,
)
from tabrec_agent.state import AgentState

from .source_selector import selected_source_context, selected_source_tables


TOOL_NAME_MAP = {
    "run_pandas_analysis": "run_pandas_sandbox",
    "generate_chart_from_latest_result": "generate_chart",
    "analyze_relationships": "analyze_relationship",
    "summarize_table": "build_summary_evidence",
    "derive_semantic_dimension": "derive_dimension",
    "explore_spreadsheet_structure": "explore_table",
}


def run_langchain_react(state: AgentState) -> dict[str, Any]:
    """Run one stock LangChain ReAct agent inside the outer LangGraph harness."""

    tables = selected_source_tables(state)
    if not tables:
        return _failed(state, "No retrieved tables are available to the ReAct agent.")

    payload = state["input"]
    config = state["config"]
    prior_messages = state.get("react_messages") or []
    try:
        context_text = ""
        if not prior_messages:
            # A continued run replays the manifest and context it already saw.
            context_text = (
                state.get("rag_context").context_text if state.get("rag_context") else ""
            )
            if not payload.oracle_workbook_paths:
                context_text = selected_source_context(state, tables[0])
        run = run_langchain_agent_on_tables(
            payload.contextual_query(),
            tables,
            config=config,
            context_text=context_text,
            repair_feedback=state.get("repair_feedback", ""),
            prior_messages=prior_messages,
            session_snapshot=state.get("react_session_snapshot") or {},
        )
    except Exception as error:  # noqa: BLE001
        return _failed(state, f"{type(error).__name__}: {error}")

    for call in run.performance.get("llm", {}).get("calls", []):
        record_llm_call(
            purpose="langchain_react",
            provider=str(call.get("provider") or "dashscope"),
            model=str(call.get("model") or config.planner_model),
            elapsed_ms=int(call.get("elapsed_ms") or 0),
            prompt_tokens=int(call.get("prompt_tokens") or 0),
            completion_tokens=int(call.get("completion_tokens") or 0),
            total_tokens=int(call.get("total_tokens") or 0),
            cached_tokens=int(call.get("cached_tokens") or 0),
            success=bool(call.get("success", True)),
        )

    observations = [
        _observation(item)
        for item in run.tool_results
    ]
    citations = _source_citations(tables, observations)
    trace = [
        AgentTraceStep(
            step=index,
            thought="Observe the current workbook state and choose the next tool.",
            action=route.removeprefix("tool:"),
            observation=None,
        )
        for index, route in enumerate(run.route_history, start=1)
        if route.startswith("tool:")
    ]
    answer = run.answer.strip()
    result = ComputeResult(
        value=answer or None,
        intermediate_steps=run.route_history,
        cited_cells=citations,
        success=bool(answer),
        error=None if answer else "LangChain ReAct agent returned an empty answer.",
        trace=trace,
    )
    return {
        "tool_observations": [*state.get("tool_observations", []), *observations],
        "react_messages": run.messages,
        "react_session_snapshot": run.session_snapshot,
        "compute_result": result,
        "final_answer": FinalAnswer(
            answer=answer or "当前未能从候选表格中得到可靠答案。",
            confidence=0.82 if answer else 0.2,
            citations=citations,
            warnings=[] if answer else [result.error or "ReAct execution failed."],
        ),
        "route_history": [
            *state.get("route_history", []),
            *[f"langchain_{route}" for route in run.route_history],
        ],
        "repair_feedback": "",
    }


def verify_langchain_react(state: AgentState) -> dict[str, Any]:
    result = state.get("compute_result")
    if result is None or not result.success:
        return {
            "verification": VerificationResult(
                passed=False,
                reason=(result.error if result else "ReAct produced no result") or "ReAct failed",
                retry_target="react_loop",
            )
        }
    route = state.get("task_route")
    if route and route.needs_chart:
        chart_ready = any(
            item.tool_name == "generate_chart" and item.success
            for item in state.get("tool_observations", [])
        )
        if not chart_ready:
            return {
                "verification": VerificationResult(
                    passed=False,
                    reason="A chart was requested, but the ReAct agent did not create a chart artifact.",
                    retry_target="react_loop",
                )
            }
    if not state.get("tool_observations"):
        return {
            "verification": VerificationResult(
                passed=False,
                reason="The answer is not grounded in any workbook tool observation.",
                retry_target="react_loop",
            )
        }
    config = state.get("config")
    if (config is None or config.require_source_citations) and not result.cited_cells:
        return {
            "verification": VerificationResult(
                passed=False,
                reason=(
                    "The answer cites no source row that can be traced back to a "
                    "workbook. Use run_pandas_analysis with explicit `evidence` "
                    "rows, or search the table, before answering."
                ),
                retry_target="react_loop",
            )
        }
    from tabrec_agent.nodes.output_review import evidence_issues

    issues = evidence_issues(state)
    if issues:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="；".join(issues),
                retry_target="react_loop",
            )
        }

    return {
        "verification": VerificationResult(
            passed=True,
            reason="ReAct answer is grounded in workbook tool output.",
            retry_target="none",
        )
    }


def prepare_langchain_retry(state: AgentState) -> dict[str, Any]:
    verification = state.get("verification")
    review = state.get("artifact_review")
    feedback = (
        getattr(review, "reason", "")
        or getattr(verification, "reason", "")
        or "The previous attempt did not satisfy the output contract."
    )
    # react_messages and react_session_snapshot are deliberately kept: the next
    # round continues the same conversation and tool session instead of starting
    # over from the workbook manifest.
    return {
        "repair_feedback": feedback,
        "compute_result": None,
        "verification": None,
        "final_answer": None,
        "artifact_review": None,
        "route_history": [
            *state.get("route_history", []),
            "langchain_react_continue"
            if state.get("react_messages")
            else "langchain_react_retry",
        ],
    }


def _observation(item: dict[str, Any]) -> ToolObservation:
    raw_name = str(item.get("tool_name") or "tool")
    name = TOOL_NAME_MAP.get(raw_name, raw_name)
    data = dict(item.get("data") or {})
    success = bool(data.get("success", True))
    if name == "analyze_relationship" and isinstance(data.get("analysis"), dict):
        data = {"success": success, **data["analysis"]}
    elif name == "build_summary_evidence" and isinstance(data.get("summary"), dict):
        data = {"success": success, **data["summary"]}
    message = str(data.get("error") or data.get("message") or "")
    if not message:
        message = f"{raw_name} {'completed' if success else 'failed'}."
    return ToolObservation(
        tool_name=name,
        success=success,
        message=message,
        data=data,
    )


def _source_citations(
    tables: list[Any],
    observations: list[ToolObservation],
) -> list[CellCitation]:
    """Cite the rows the agent actually used, attributed to their real source table.

    Every row the tool session hands out carries `_source_table_id` and
    `_source_row`, so attribution is read from the row itself rather than guessed
    from the candidate order. When nothing traceable was used the result is empty
    on purpose: verify then reports an ungrounded answer instead of accepting a
    placeholder citation.
    """
    known = {table.table_id for table in tables}
    handles = {f"table_{index}": table for index, table in enumerate(tables)}
    seen: set[tuple[str, int]] = set()
    cited: list[CellCitation] = []

    def add(table_id: Any, row: Any) -> None:
        if not isinstance(row, int) or str(table_id) not in known:
            return
        key = (str(table_id), row)
        if key in seen:
            return
        seen.add(key)
        cited.append(CellCitation(table_id=str(table_id), row=row))

    for observation in observations:
        if not observation.success:
            continue
        data = observation.data
        # A source preview is whatever happened to sit at the top of the table,
        # not evidence the agent selected; citing it would launder the check.
        if data.get("evidence_source") != "source_preview":
            for row in data.get("evidence_rows") or []:
                if isinstance(row, dict):
                    add(row.get("_source_table_id"), row.get("_source_row"))
        if observation.tool_name == "derive_dimension":
            for row in data.get("rows") or []:
                if isinstance(row, dict):
                    add(row.get("_source_table_id"), row.get("_source_row"))
        if observation.tool_name == "search_rows":
            table = handles.get(str(data.get("table")))
            if table is not None:
                data_start = int(table.metadata.get("data_start_row") or 1)
                for match in data.get("matches") or []:
                    if isinstance(match, dict):
                        index = match.get("row")
                        if isinstance(index, int):
                            add(table.table_id, data_start + index)
    return cited[:30]


def _failed(state: AgentState, message: str) -> dict[str, Any]:
    result = ComputeResult(success=False, error=message)
    return {
        "compute_result": result,
        "errors": [
            *state.get("errors", []),
            AgentError(node="langchain_react", message=message),
        ],
        "route_history": [*state.get("route_history", []), "langchain_react_failed"],
    }
