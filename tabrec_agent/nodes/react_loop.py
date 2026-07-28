from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from tabrec_agent.analysis_tools import (
    analyze_relationship,
    build_summary_evidence,
    profile_table,
)
from tabrec_agent.plan_validation import assess_query_spec
from tabrec_agent.schemas import (
    AgentError,
    AgentTraceStep,
    CellCitation,
    ComputeResult,
    ExplorationRequest,
    ExplorationReport,
    QuerySpec,
    ReActAction,
    TaskRoute,
    ToolObservation,
)
from tabrec_agent.state import AgentState


def plan_react_action(state: AgentState) -> dict:
    """Use the stable plan by default and enter ReAct only when evidence is weak."""

    observations = state.get("tool_observations", [])
    config = state.get("config")
    updates: dict[str, Any] = {}

    if not state.get("retrieved_tables"):
        action = ReActAction(
            tool_name="ask_clarification",
            rationale="No retrieved table is available for tool execution.",
            args={"question": "没有找到足够相关的表格，请补充业务范围、字段名或时间范围。"},
        )
        return _planned_action(state, action, updates)

    if state.get("react_step", 0) > (config.react_max_steps if config else 6):
        action = ReActAction(
            tool_name="finish",
            rationale="Reached max ReAct steps.",
        )
        return _planned_action(state, action, updates)

    spec = state.get("query_spec")
    decision_state = state
    if spec is None:
        spec, planner_error = _create_query_spec(state)
        updates["query_spec"] = spec
        updates["task_route"] = _route_from_spec(spec, state.get("task_route"))
        if state.get("repair_feedback"):
            updates["repair_feedback"] = ""
            decision_state = {**state, "repair_feedback": ""}
        if planner_error:
            updates["errors"] = [
                *state.get("errors", []),
                AgentError(
                    node="qwen_planner",
                    message=planner_error,
                    detail={"fallback": "rule"},
                ),
            ]

    review = state.get("artifact_review")
    explorer_replan_applied = _explorer_replan_applied(state)
    if (
        state.get("repair_feedback")
        and review is not None
        and review.repair_target in {"plan", "chart"}
    ):
        action = ReActAction(
            tool_name="replan",
            rationale=state["repair_feedback"],
        )
    elif (
        explorer_replan_applied
        and spec.confidence
        < (config.exploration_confidence_threshold if config else 0.6)
    ):
        report = state.get("exploration_report")
        action = ReActAction(
            tool_name="ask_clarification",
            rationale="Exploration and one replan could not produce a reliable plan.",
            args={
                "question": (
                    report.premise_conflict
                    if report and report.premise_conflict
                    else report.reason
                    if report
                    else "当前表格仍无法唯一确定问题，请补充对象、字段或时间范围。"
                )
            },
        )
    elif _needs_exploration(decision_state, spec):
        if config and config.enable_spreadsheet_explorer:
            action, exploration_error, explorer_updates = (
                _run_spreadsheet_explorer_action(decision_state, spec)
            )
            updates.update(explorer_updates)
        else:
            action, exploration_error = _choose_exploration_action(decision_state, spec)
        action = _normalize_execution_action(action, spec)
        if exploration_error:
            updates["errors"] = [
                *updates.get("errors", state.get("errors", [])),
                AgentError(
                    node="react_explorer",
                    message=exploration_error,
                    detail={"fallback": action.tool_name},
                ),
            ]
    else:
        action = _default_action_for_spec(state, spec)
    return _planned_action(state, action, updates)


def execute_react_action(state: AgentState) -> dict:
    action = state["pending_action"]
    if action.tool_name == "inspect_table":
        return _inspect_table(state, action)
    if action.tool_name == "search_cells":
        return _search_cells(state, action)
    if action.tool_name == "replan":
        return _replan(state, action)
    if action.tool_name == "execute_table_plan":
        return _execute_table_plan(state, action)
    if action.tool_name == "run_calculation":
        return _run_calculation(state, action)
    if action.tool_name == "generate_chart":
        return _generate_chart(state, action)
    if action.tool_name == "profile_table":
        return _profile_table(state, action)
    if action.tool_name == "analyze_relationship":
        return _analyze_relationship(state, action)
    if action.tool_name == "build_summary_evidence":
        return _build_summary_evidence(state, action)
    if action.tool_name == "ask_clarification":
        return _ask_clarification(state, action)
    return {
        "route_history": [*state.get("route_history", []), "execute_action:finish"],
    }


def _create_query_spec(state: AgentState) -> tuple[QuerySpec, str | None]:
    config = state["config"]
    is_mock = state["input"].index_name.startswith("mock")
    if not is_mock and config.planner_provider != "rule":
        try:
            from tabrec_agent.integrations.qwen_planner import (
                plan_query,
                planner_available,
            )

            if planner_available(config):
                return (
                    plan_query(
                        state["input"].user_query,
                        state["retrieved_tables"],
                        state.get("retrieved_table_cards", []),
                        config,
                        operation_hint=(
                            state.get("task_route").operation
                            if state.get("task_route")
                            else None
                        ),
                        observations=state.get("tool_observations", []),
                        repair_feedback=state.get("repair_feedback", ""),
                    ),
                    None,
                )
            if config.planner_provider == "dashscope":
                raise RuntimeError("DashScope planner is enabled but its API key is missing")
        except Exception as error:  # noqa: BLE001
            fallback = assess_query_spec(
                state["input"].user_query,
                _rule_query_spec(state),
                state["retrieved_tables"],
            )
            return fallback, str(error)
    return (
        assess_query_spec(
            state["input"].user_query,
            _rule_query_spec(state),
            state["retrieved_tables"],
        ),
        None,
    )


def _needs_exploration(state: AgentState, spec: QuerySpec) -> bool:
    if state["input"].index_name.startswith("mock"):
        return False
    config = state.get("config")
    threshold = config.exploration_confidence_threshold if config else 0.6
    if state.get("repair_feedback"):
        return True
    if spec.operation == "clarify" or spec.confidence < threshold:
        return True
    if state.get("exploration_report") is None:
        target_indices = spec.target_table_indices or [spec.target_table_index]
        for index in target_indices:
            if not isinstance(index, int) or not 0 <= index < len(state.get("retrieved_tables", [])):
                continue
            parser_issues = state["retrieved_tables"][index].metadata.get(
                "parser_issues", []
            )
            if parser_issues:
                return True
    failed = [
        item
        for item in state.get("tool_observations", [])
        if item.tool_name
        in {"execute_table_plan", "run_calculation", "generate_chart"}
        and not item.success
    ]
    return bool(failed)


def _explorer_replan_applied(state: AgentState) -> bool:
    observations = state.get("tool_observations", [])
    explorer_index = next(
        (
            index
            for index in range(len(observations) - 1, -1, -1)
            if observations[index].tool_name == "spreadsheet_explorer"
        ),
        None,
    )
    if explorer_index is None:
        return False
    return any(
        item.tool_name == "replan"
        for item in observations[explorer_index + 1 :]
    )


def _run_spreadsheet_explorer_action(
    state: AgentState,
    spec: QuerySpec,
) -> tuple[ReActAction, str | None, dict[str, Any]]:
    from tabrec_agent.exploration import run_spreadsheet_explorer

    parser_issues = []
    for index, table in enumerate(state.get("retrieved_tables", [])):
        parser_issues.extend(
            f"table[{index}]:{issue}"
            for issue in table.metadata.get("parser_issues", [])
        )
    request = ExplorationRequest(
        user_query=state["input"].user_query,
        candidate_tables=state.get("retrieved_tables", []),
        current_query_spec=spec,
        parser_issues=parser_issues,
        validation_issues=spec.validation_issues,
        previous_observations=state.get("tool_observations", []),
        repair_feedback=state.get("repair_feedback", ""),
    )
    try:
        report, explorer_observations, explorer_errors = run_spreadsheet_explorer(
            request,
            state["config"],
        )
    except Exception as error:  # noqa: BLE001
        return _fallback_exploration_action(state, spec), str(error), {}

    main_observation = ToolObservation(
        tool_name="spreadsheet_explorer",
        success=report.status == "resolved",
        message=report.reason,
        data={
            "report": report.model_dump(),
            "subagent_observations": [
                item.model_dump() for item in explorer_observations
            ],
        },
    )
    updates: dict[str, Any] = {
        "exploration_report": report,
        "explorer_observations": explorer_observations,
        "tool_observations": [
            *state.get("tool_observations", []),
            main_observation,
        ],
        "route_history": [
            *state.get("route_history", []),
            f"spreadsheet_explorer:{report.recommended_action}",
        ],
    }
    if explorer_errors:
        updates["errors"] = [
            *state.get("errors", []),
            *[
                AgentError(
                    node="spreadsheet_explorer",
                    message=message,
                    detail={"fallback": report.recommended_action},
                )
                for message in explorer_errors
            ],
        ]
    return _action_from_exploration_report(state, spec, report), None, updates


def _action_from_exploration_report(
    state: AgentState,
    spec: QuerySpec,
    report: ExplorationReport,
) -> ReActAction:
    if report.recommended_action == "clarify":
        question = report.premise_conflict or report.reason
        return ReActAction(
            tool_name="ask_clarification",
            rationale=report.reason,
            args={"question": question},
        )
    if report.recommended_action == "replan":
        return ReActAction(
            tool_name="replan",
            rationale=report.reason,
            args={"exploration_report": report.model_dump()},
        )
    return _default_action_for_spec(state, spec)


def _choose_exploration_action(
    state: AgentState,
    spec: QuerySpec,
) -> tuple[ReActAction, str | None]:
    config = state["config"]
    if config.planner_provider != "rule":
        try:
            from tabrec_agent.integrations.qwen_planner import (
                choose_exploration_action,
                planner_available,
            )

            if planner_available(config):
                return (
                    choose_exploration_action(
                        state["input"].user_query,
                        spec,
                        state["retrieved_tables"],
                        state.get("tool_observations", []),
                        config,
                        repair_feedback=state.get("repair_feedback", ""),
                    ),
                    None,
                )
        except Exception as error:  # noqa: BLE001
            return _fallback_exploration_action(state, spec), str(error)
    return _fallback_exploration_action(state, spec), None


def _fallback_exploration_action(
    state: AgentState,
    spec: QuerySpec,
) -> ReActAction:
    if spec.operation == "analyze":
        return _next_analysis_action(state, spec)
    inspected = {
        int(item.data.get("table_index"))
        for item in state.get("tool_observations", [])
        if item.tool_name == "inspect_table"
        and item.success
        and item.data.get("table_index") is not None
    }
    for index in range(min(len(state.get("retrieved_tables", [])), 8)):
        if index not in inspected:
            return ReActAction(
                tool_name="inspect_table",
                rationale="Inspect another candidate before giving up.",
                args={"table_index": index},
            )
    if spec.operation == "clarify":
        return ReActAction(
            tool_name="ask_clarification",
            rationale=spec.reason or "Exploration could not resolve the ambiguity.",
            args={
                "question": spec.answer_instruction
                or "当前候选表仍不足以唯一确定问题，请补充对象、指标或时间范围。"
            },
        )
    return _default_action_for_spec(state, spec)


def _default_action_for_spec(
    state: AgentState,
    spec: QuerySpec,
) -> ReActAction:
    observations = state.get("tool_observations", [])
    target_index = _safe_table_index(spec.target_table_index, state)
    if spec.operation == "analyze":
        return _next_analysis_action(state, spec)
    if spec.operation == "clarify":
        return ReActAction(
            tool_name="ask_clarification",
            rationale=spec.reason or "The planner found an unresolved ambiguity.",
            args={
                "question": spec.answer_instruction
                or "请补充更具体的分析对象、指标或时间范围。"
            },
        )
    tool_name = {
        "visualize": "generate_chart",
        "calculate": "run_calculation",
        "lookup": "execute_table_plan",
        "compare": "execute_table_plan",
        "summarize": "execute_table_plan",
    }.get(spec.operation, "execute_table_plan")
    if any(item.tool_name == tool_name and item.success for item in observations):
        return ReActAction(
            tool_name="finish",
            rationale="The deterministic plan already produced a successful result.",
        )
    return ReActAction(
        tool_name=tool_name,
        rationale=f"Execute the stable {spec.operation} plan with deterministic tools.",
        args={
            "table_index": target_index,
            "table_indices": spec.target_table_indices or [target_index],
        },
    )


def _next_analysis_action(state: AgentState, spec: QuerySpec) -> ReActAction:
    observations = state.get("tool_observations", [])
    target_index = _safe_table_index(spec.target_table_index, state)
    profiled = any(
        item.tool_name == "profile_table"
        and item.success
        and item.data.get("table_index") == target_index
        for item in observations
    )
    if not profiled:
        return ReActAction(
            tool_name="profile_table",
            rationale="Profile every row before selecting a statistical method.",
            args={
                "table_index": target_index,
                "columns": spec.analysis_columns,
            },
        )

    tool_name = (
        "analyze_relationship"
        if spec.analysis_type == "relationship"
        else "build_summary_evidence"
    )
    if any(item.tool_name == tool_name and item.success for item in observations):
        return ReActAction(
            tool_name="finish",
            rationale="The requested analysis has produced a successful result.",
        )
    return ReActAction(
        tool_name=tool_name,
        rationale=(
            "Run type-aware statistical relationship analysis."
            if tool_name == "analyze_relationship"
            else "Build complete evidence for semantic table interpretation."
        ),
        args={
            "table_index": target_index,
            "columns": spec.analysis_columns,
        },
    )


def _normalize_execution_action(
    action: ReActAction,
    spec: QuerySpec,
) -> ReActAction:
    expected = {
        "visualize": "generate_chart",
        "calculate": "run_calculation",
        "lookup": "execute_table_plan",
        "compare": "execute_table_plan",
        "summarize": "execute_table_plan",
    }.get(spec.operation)
    execution_tools = {
        "execute_table_plan",
        "run_calculation",
        "generate_chart",
    }
    if expected and action.tool_name in execution_tools and action.tool_name != expected:
        return action.model_copy(
            update={
                "tool_name": expected,
                "rationale": (
                    f"{action.rationale} Normalized to {expected} for "
                    f"operation={spec.operation}."
                ),
            }
        )
    return action


def _rule_query_spec(state: AgentState) -> QuerySpec:
    query = state["input"].user_query
    route = state.get("task_route")
    operation = route.operation if route else "lookup"
    table = state["retrieved_tables"][0]
    aggregation = _infer_aggregation(query) if operation == "calculate" else "none"
    analysis_type = (
        "relationship"
        if operation == "analyze" and _asks_relationship(query)
        else "summary"
        if operation == "analyze"
        else "auto"
    )
    analysis_columns = (
        _infer_analysis_columns(query, table.columns)
        if analysis_type == "relationship"
        else []
    )
    x_column = _select_x_column(table.rows, table.columns)
    value_column = (
        _infer_lookup_value_column(query, table.columns)
        if operation == "lookup"
        else _select_y_column(query, table.rows, table.columns)
    )
    limit = _infer_limit(query)
    sort_order = "asc" if aggregation == "min" else "desc"
    return QuerySpec(
        metric=value_column,
        operation=operation,
        target_table_index=0,
        target_table_indices=[0],
        x_column=x_column,
        y_column=value_column,
        value_column=value_column,
        answer_columns=[value_column] if operation == "lookup" and value_column else [],
        aggregation=aggregation,
        analysis_type=analysis_type,
        analysis_columns=analysis_columns,
        analysis_target_column=(
            analysis_columns[-1] if len(analysis_columns) > 2 else None
        ),
        sort_by=value_column if aggregation in {"max", "min"} else None,
        sort_order=sort_order,
        limit=limit,
        chart_type=_select_chart_type(query),
        output_format="chart" if operation == "visualize" else "number"
        if operation == "calculate"
        else "text",
        target_table_ids=[table.table_id],
        confidence=0.55,
        reason="Deterministic fallback planner.",
        planner="rule",
    )


def _route_from_spec(spec: QuerySpec, fallback: TaskRoute | None) -> TaskRoute:
    if spec.operation not in {
        "lookup",
        "calculate",
        "visualize",
        "compare",
        "summarize",
        "analyze",
        "clarify",
    }:
        return fallback or TaskRoute(operation="lookup")
    return TaskRoute(
        operation=spec.operation,
        confidence=spec.confidence,
        reason=spec.reason or f"Planned by {spec.planner}.",
        needs_chart=spec.operation == "visualize",
        needs_calculation=spec.operation
        in {"calculate", "visualize", "compare", "analyze"},
    )


def _planned_action(
    state: AgentState,
    action: ReActAction,
    updates: dict[str, Any],
) -> dict:
    return {
        **updates,
        "pending_action": action,
        "route_history": [
            *updates.get("route_history", state.get("route_history", [])),
            f"plan_action:{action.tool_name}",
        ],
    }


def _inspect_table(state: AgentState, action: ReActAction) -> dict:
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    observation = ToolObservation(
        tool_name="inspect_table",
        success=True,
        message=(
            f"Inspected table {table.table_id} with {len(table.rows)} rows and "
            f"columns: {', '.join(table.columns)}."
        ),
        data={
            "table_index": table_index,
            "table_id": table.table_id,
            "title": table.title,
            "columns": table.columns,
            "sample_rows": table.rows[:5],
            "parser": table.metadata.get("parser"),
            "header_rows": table.metadata.get("header_rows"),
        },
    )
    return _append_observation(state, observation)


def _profile_table(state: AgentState, action: ReActAction) -> dict:
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    requested = action.args.get("columns") or state["query_spec"].analysis_columns
    try:
        data = profile_table(table, [str(item) for item in requested] or None)
    except (TypeError, ValueError) as error:
        return _failed_tool(state, "profile_table", str(error), {})
    data["table_index"] = table_index
    observation = ToolObservation(
        tool_name="profile_table",
        success=True,
        message=(
            f"Profiled {data['row_count']} rows and {data['column_count']} columns; "
            f"constant columns={len(data['constant_columns'])}."
        ),
        data=data,
    )
    return _append_observation(state, observation)


def _analyze_relationship(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    columns = [str(item) for item in (action.args.get("columns") or [])]
    columns = columns or spec.analysis_columns
    profile_observation = next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name == "profile_table"
            and item.success
            and item.data.get("table_index") == table_index
        ),
        None,
    )
    available_columns = (
        list(profile_observation.data.get("columns", {}))
        if profile_observation
        else table.columns
    )
    aliases = profile_observation.data.get("column_aliases", {}) if profile_observation else {}
    columns = [str(aliases.get(column, column)) for column in columns]
    columns = columns or _infer_analysis_columns(
        state["input"].user_query,
        available_columns,
    )
    target_column = spec.analysis_target_column
    if target_column:
        target_column = str(aliases.get(target_column, target_column))
    elif len(columns) > 2:
        target_column = columns[-1]
    try:
        data = analyze_relationship(
            table,
            columns,
            target_column=target_column,
            significance_level=spec.significance_level,
        )
    except (ImportError, TypeError, ValueError) as error:
        return _failed_tool(
            state,
            "analyze_relationship",
            str(error),
            {"columns": columns},
        )

    frame = _prepared_frame(table, spec)
    message = " ".join(
        str(item.get("conclusion") or "")
        for item in data["analyses"]
        if item.get("conclusion")
    ) or data["interpretation_hint"]
    result = ComputeResult(
        value=message,
        intermediate_steps=[
            f"profile all {len(table.rows)} rows",
            "select method from actual column types",
            data["interpretation_hint"],
        ],
        cited_cells=_citations_from_frame(table.table_id, frame.head(30)),
        success=bool(data["analyses"]),
        error=None if data["analyses"] else "No valid relationship analysis was produced.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Run deterministic type-aware statistics over all table rows.",
                action="analyze_relationship",
                observation=message,
            )
        ],
    )
    observation = ToolObservation(
        tool_name="analyze_relationship",
        success=result.success,
        message=message,
        data={
            **data,
            "table_index": table_index,
            "rows": profile_table(table, columns, sample_limit=7)["sample_rows"],
        },
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _build_summary_evidence(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    data = build_summary_evidence(table)
    frame = _prepared_frame(table, spec)
    numeric = list(data["numeric_columns"])
    message = (
        f"{table.title or table.sheet_name} contains {data['row_count']} rows and "
        f"{data['column_count']} columns. Numeric fields: "
        + (", ".join(numeric[:8]) if numeric else "none")
        + ". Use the structured evidence to explain its purpose and key findings."
    )
    result = ComputeResult(
        value=message,
        intermediate_steps=[
            "profile all rows and columns",
            "extract numeric and categorical distributions",
            "detect total rows and data-quality issues",
        ],
        cited_cells=_citations_from_frame(table.table_id, frame.head(30)),
        success=not frame.empty,
        error=None if not frame.empty else "The table has no rows to summarize.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Build complete evidence before semantic summarization.",
                action="build_summary_evidence",
                observation=message,
            )
        ],
    )
    observation = ToolObservation(
        tool_name="build_summary_evidence",
        success=result.success,
        message=message,
        data={
            **data,
            "table_index": table_index,
            "rows": data["representative_rows"],
        },
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _search_cells(state: AgentState, action: ReActAction) -> dict:
    raw_terms = action.args.get("terms") or []
    if isinstance(raw_terms, str):
        raw_terms = [raw_terms]
    terms = [str(term).strip() for term in raw_terms if str(term).strip()]
    if not terms:
        query = state["input"].user_query
        terms = [
            token
            for token in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", query)
            if token not in {"哪些", "什么", "多少", "一下", "进行"}
        ][:6]

    requested_index = action.args.get("table_index", -1)
    if requested_index in (None, -1, "-1"):
        indices = range(min(len(state["retrieved_tables"]), 8))
    else:
        indices = [_safe_table_index(requested_index, state)]

    matches = []
    for table_index in indices:
        table = state["retrieved_tables"][table_index]
        for row_index, row in enumerate(table.rows):
            for column, value in row.items():
                text = str(value)
                matched_terms = [
                    term for term in terms if term.lower() in text.lower()
                ]
                if matched_terms:
                    matches.append(
                        {
                            "table_index": table_index,
                            "table_id": table.table_id,
                            "sheet": table.sheet_name,
                            "row": row_index,
                            "column": column,
                            "value": value,
                            "matched_terms": matched_terms,
                        }
                    )
                if len(matches) >= 30:
                    break
            if len(matches) >= 30:
                break
        if len(matches) >= 30:
            break

    observation = ToolObservation(
        tool_name="search_cells",
        success=bool(matches),
        message=f"Searched {len(list(indices))} candidate tables and found {len(matches)} cells.",
        data={"terms": terms, "matches": matches},
    )
    return _append_observation(state, observation)


def _replan(state: AgentState, action: ReActAction) -> dict:
    previous_spec = state.get("query_spec")
    try:
        candidate, planner_error = _create_query_spec({**state, "query_spec": None})
    except Exception as error:  # noqa: BLE001
        return _failed_tool(
            state,
            "replan",
            f"Could not revise the plan: {error}",
            {},
        )

    keep_previous = bool(
        previous_spec
        and (
            planner_error
            or candidate.confidence < 0.6
            or (
                candidate.operation == "clarify"
                and previous_spec.operation != "clarify"
            )
        )
    )
    spec = previous_spec if keep_previous else candidate
    observation = ToolObservation(
        tool_name="replan",
        success=True,
        message=(
            f"Replanned operation={spec.operation}, table={spec.target_table_index}, "
            f"confidence={spec.confidence:.2f}."
        ),
        data={
            "query_spec": spec.model_dump(),
            "candidate_query_spec": candidate.model_dump(),
            "preserved_previous_plan": keep_previous,
            "rationale": action.rationale,
        },
    )
    updates = _append_observation(state, observation)
    if planner_error:
        updates["errors"] = [
            *state.get("errors", []),
            AgentError(
                node="qwen_replanner",
                message=planner_error,
                detail={"fallback": "rule"},
            ),
        ]
    return {
        **updates,
        "query_spec": spec,
        "task_route": _route_from_spec(spec, state.get("task_route")),
        "compute_result": None,
        "repair_feedback": "",
    }


def _execute_table_plan(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    if spec.operation == "compare":
        return _execute_compare(state, spec)

    target_indices = spec.target_table_indices or [
        _safe_table_index(action.args.get("table_index", 0), state)
    ]
    target_indices = list(
        dict.fromkeys(_safe_table_index(index, state) for index in target_indices)
    )
    if spec.operation == "lookup" and len(target_indices) > 1:
        return _execute_union_lookup(state, spec, target_indices)

    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    if spec.operation == "lookup":
        spec = _enrich_lookup_spec(state["input"].user_query, spec, table)
    frame = _prepared_frame(table, spec)
    if spec.sort_by and spec.sort_by in frame.columns:
        frame = _sort_frame(frame, spec.sort_by, spec.sort_order)
    matched_row_count = len(frame)
    frame = frame.head(spec.limit)

    citation_column = None
    if spec.operation == "summarize":
        value, data = _summarize_frame(table, frame, spec)
    elif spec.operation == "lookup":
        answer_columns = _lookup_answer_columns(spec, table.columns)
        citation_column = answer_columns[0] if answer_columns else None
        answer_frame = frame[answer_columns] if answer_columns else frame
        answer_rows = _records(answer_frame)
        if len(answer_columns) == 1 and len(frame) == 1:
            cell_value = frame.iloc[0][answer_columns[0]]
            value = f"{answer_columns[0]}：{cell_value}"
        elif len(answer_columns) == 1:
            values = [
                item
                for item in frame[answer_columns[0]].dropna().astype(str).unique().tolist()
                if item.strip()
            ]
            value = f"{answer_columns[0]}：" + "、".join(values[: spec.limit])
        elif answer_columns and len(frame) == 1:
            value = "，".join(
                f"{column}：{frame.iloc[0][column]}" for column in answer_columns
            )
        else:
            value = f"找到 {len(frame)} 条符合条件的记录。"
        evidence_columns = [
            condition.get("column")
            for condition in spec.filter_conditions
            if condition.get("column") in frame.columns
        ]
        evidence_columns.extend(answer_columns)
        evidence_columns = list(dict.fromkeys(evidence_columns))
        preview_frame = frame[evidence_columns] if evidence_columns else frame
        data = {
            "operation": "lookup",
            "rows": _records(preview_frame),
            "answer_rows": answer_rows,
            "matched_rows_full": _records(frame),
            "filters": spec.filter_conditions,
            "value_column": citation_column,
            "answer_columns": answer_columns,
            "row_count": matched_row_count,
            "returned_row_count": len(frame),
        }
    else:
        value = f"找到 {len(frame)} 条符合条件的记录。"
        data = {
            "operation": "lookup",
            "rows": _records(frame),
            "filters": spec.filter_conditions,
            "row_count": len(frame),
        }

    citations = _citations_from_frame(
        table.table_id,
        frame,
        column=citation_column,
    )
    result = ComputeResult(
        value=value,
        intermediate_steps=_plan_steps(spec, len(frame)),
        cited_cells=citations,
        success=bool(citations),
        error=None if citations else "No rows matched the structured plan.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought=f"Execute the {spec.operation} QuerySpec with pandas.",
                action="execute_table_plan",
                observation=str(value),
            )
        ],
    )
    observation = ToolObservation(
        tool_name="execute_table_plan",
        success=result.success,
        message=str(value),
        data={"table_id": table.table_id, **data},
    )
    return {
        **_append_observation(state, observation),
        "query_spec": spec,
        "compute_result": result,
    }


def _execute_union_lookup(
    state: AgentState,
    spec: QuerySpec,
    table_indices: list[int],
) -> dict:
    query = state["input"].user_query
    primary = state["retrieved_tables"][table_indices[0]]
    spec = _enrich_lookup_spec(query, spec, primary).model_copy(
        update={"combine_mode": "union"}
    )
    frames: list[pd.DataFrame] = []
    executed_indices: list[int] = []
    skipped_tables: list[dict[str, Any]] = []

    for table_index in table_indices:
        table = state["retrieved_tables"][table_index]
        local_spec, aliases, missing = _lookup_spec_for_table(spec, table)
        if missing:
            skipped_tables.append(
                {
                    "table_index": table_index,
                    "table_id": table.table_id,
                    "sheet": table.sheet_name,
                    "missing_columns": missing,
                }
            )
            continue

        frame = _prepared_frame(table, local_spec)
        for canonical, actual in aliases.items():
            if canonical not in frame.columns and actual in frame.columns:
                frame[canonical] = frame[actual]
        frame["_source_table_id"] = table.table_id
        frame["来源工作簿"] = _workbook_name(table.workbook_id)
        frame["来源工作表"] = table.sheet_name
        frame["来源行"] = frame["_source_row"]
        frames.append(frame)
        executed_indices.append(table_index)

    if not frames:
        return _failed_tool(
            state,
            "execute_table_plan",
            "No selected worksheet has all columns required by the lookup plan.",
            {
                "combine_mode": "union",
                "requested_table_indices": table_indices,
                "skipped_tables": skipped_tables,
            },
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    if spec.sort_by and spec.sort_by in combined.columns:
        combined = _sort_frame(combined, spec.sort_by, spec.sort_order)
    matched_row_count = len(combined)
    combined = combined.head(spec.limit)

    answer_columns = [
        column for column in _lookup_answer_columns(spec, list(combined.columns))
        if column in combined.columns
    ]
    citation_column = answer_columns[0] if answer_columns else None
    provenance_columns = [
        column
        for column in ("来源工作簿", "来源工作表")
        if column in combined.columns
    ]
    answer_frame_columns = list(dict.fromkeys([*answer_columns, *provenance_columns]))
    answer_frame = (
        combined[answer_frame_columns] if answer_frame_columns else combined
    )
    answer_rows = _records(answer_frame)
    value = _lookup_result_value(combined, answer_columns)

    evidence_columns = [
        condition.get("column")
        for condition in spec.filter_conditions
        if condition.get("column") in combined.columns
    ]
    evidence_columns.extend(answer_columns)
    evidence_columns.extend(["来源工作簿", "来源工作表", "来源行"])
    evidence_columns = [
        column for column in dict.fromkeys(evidence_columns)
        if column in combined.columns
    ]
    preview_frame = combined[evidence_columns] if evidence_columns else combined
    citations = _citations_from_union_frame(combined, citation_column)
    result = ComputeResult(
        value=value,
        intermediate_steps=_plan_steps(spec, matched_row_count)
        + [
            f"union worksheets: requested={table_indices}; executed={executed_indices}",
            f"skipped worksheets: {len(skipped_tables)}",
        ],
        cited_cells=citations,
        success=bool(citations),
        error=None if citations else "No rows matched the cross-sheet lookup plan.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Execute the lookup on each selected worksheet and union the rows.",
                action="execute_table_plan",
                observation=str(value),
            )
        ],
    )
    observation = ToolObservation(
        tool_name="execute_table_plan",
        success=result.success,
        message=str(value),
        data={
            "operation": "lookup",
            "combine_mode": "union",
            "table_ids": [
                state["retrieved_tables"][index].table_id for index in executed_indices
            ],
            "requested_table_indices": table_indices,
            "executed_table_indices": executed_indices,
            "skipped_tables": skipped_tables,
            "rows": _records(preview_frame),
            "answer_rows": answer_rows,
            "matched_rows_full": _records(combined),
            "filters": spec.filter_conditions,
            "value_column": citation_column,
            "answer_columns": answer_columns,
            "row_count": matched_row_count,
            "returned_row_count": len(combined),
        },
    )
    return {
        **_append_observation(state, observation),
        "query_spec": spec,
        "compute_result": result,
    }


def _lookup_spec_for_table(
    spec: QuerySpec,
    table: Any,
) -> tuple[QuerySpec, dict[str, str], list[str]]:
    aliases: dict[str, str] = {}
    missing: list[str] = []

    def resolve(column: str | None, *, required: bool = False) -> str | None:
        if not column:
            return None
        matched = _resolve_column_for_table(column, table.columns)
        if matched:
            aliases[column] = matched
        elif required:
            missing.append(column)
        return matched

    conditions = []
    for condition in spec.filter_conditions:
        column = resolve(condition.get("column"), required=True)
        if column:
            conditions.append({**condition, "column": column})

    answer_columns = [
        matched
        for column in spec.answer_columns
        if (matched := resolve(column, required=True))
    ]
    updates = {
        "filter_conditions": conditions,
        "answer_columns": answer_columns,
        "metric": resolve(spec.metric),
        "value_column": resolve(spec.value_column),
        "sort_by": resolve(spec.sort_by),
    }
    return spec.model_copy(update=updates), aliases, list(dict.fromkeys(missing))


def _resolve_column_for_table(column: str, columns: list[str]) -> str | None:
    if column in columns:
        return column
    normalized = _normalize_analysis_text(column)
    exact = [item for item in columns if _normalize_analysis_text(item) == normalized]
    if len(exact) == 1:
        return exact[0]
    leaf = _normalize_analysis_text(re.split(r"\s*>\s*", column)[-1])
    leaf_matches = [
        item
        for item in columns
        if _normalize_analysis_text(re.split(r"\s*>\s*", item)[-1]) == leaf
    ]
    return leaf_matches[0] if len(leaf_matches) == 1 else None


def _workbook_name(workbook_id: str) -> str:
    return str(workbook_id).replace("\\", "/").rsplit("/", 1)[-1]


def _lookup_result_value(frame: pd.DataFrame, answer_columns: list[str]) -> str:
    if len(answer_columns) == 1 and len(frame) == 1:
        return f"{answer_columns[0]}：{frame.iloc[0][answer_columns[0]]}"
    if len(answer_columns) == 1:
        values = [
            item
            for item in frame[answer_columns[0]].dropna().astype(str).unique().tolist()
            if item.strip()
        ]
        return f"{answer_columns[0]}：" + "、".join(values)
    if answer_columns and len(frame) == 1:
        return "，".join(
            f"{column}：{frame.iloc[0][column]}" for column in answer_columns
        )
    return f"在 {frame['来源工作表'].nunique()} 个工作表中找到 {len(frame)} 条符合条件的记录。"


def _run_calculation(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    frame = _prepared_frame(table, spec)
    value_column = (
        spec.value_column
        or spec.y_column
        or spec.metric
        or _select_y_column(state["input"].user_query, table.rows, table.columns)
    )
    aggregation = spec.aggregation
    if aggregation == "none":
        aggregation = _infer_aggregation(state["input"].user_query)

    if frame.empty:
        return _failed_tool(
            state,
            "run_calculation",
            "No rows remain after applying the planned filters.",
            {"filters": spec.filter_conditions},
        )

    if spec.group_by and spec.group_by in frame.columns:
        return _execute_grouped_calculation(
            state,
            table,
            frame,
            spec,
            value_column,
            aggregation,
        )

    if aggregation == "count":
        value: float | str = float(len(frame))
        evidence = frame.head(min(spec.limit, 20))
        unit = "count"
        result_rows = _records(evidence)
    else:
        if not value_column or value_column not in frame.columns:
            return _failed_tool(
                state,
                "run_calculation",
                "The planned numeric value column is unavailable.",
                {"value_column": value_column, "columns": list(frame.columns)},
            )
        numeric = _numeric_series(frame[value_column])
        valid = frame[numeric.notna()].copy()
        valid["_numeric_value"] = numeric[numeric.notna()]
        if valid.empty:
            return _failed_tool(
                state,
                "run_calculation",
                f"Column {value_column!r} has no numeric values after filtering.",
                {"value_column": value_column},
            )
        try:
            value, evidence, unit = _aggregate_frame(
                valid,
                value_column,
                aggregation,
                spec,
            )
        except ValueError as error:
            return _failed_tool(
                state,
                "run_calculation",
                str(error),
                {"aggregation": aggregation, "value_column": value_column},
            )
        result_rows = _records(evidence.drop(columns=["_numeric_value"], errors="ignore"))

    citations = _citations_from_frame(
        table.table_id,
        evidence,
        column=value_column,
    )
    message = _calculation_message(
        aggregation,
        value_column or "rows",
        value,
        spec.group_by,
        result_rows,
    )
    result = ComputeResult(
        value=value,
        unit=unit,
        intermediate_steps=_plan_steps(spec, len(frame))
        + [f"{aggregation}: executed on {len(frame)} filtered rows."],
        cited_cells=citations,
        success=True,
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Execute filtering and arithmetic with pandas.",
                action="run_calculation",
                observation=message,
            )
        ],
    )
    observation = ToolObservation(
        tool_name="run_calculation",
        success=True,
        message=message,
        data={
            "operation": aggregation,
            "metric_column": value_column,
            "value": value,
            "unit": unit,
            "rows_used": len(frame),
            "filters": spec.filter_conditions,
            "group_by": spec.group_by,
            "result_rows": result_rows,
            "evidence_rows": result_rows[:20],
        },
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _execute_grouped_calculation(
    state: AgentState,
    table: Any,
    frame: pd.DataFrame,
    spec: QuerySpec,
    value_column: str | None,
    aggregation: str,
) -> dict:
    group_by = spec.group_by
    if aggregation == "count":
        grouped = frame.groupby(group_by, dropna=False).size().reset_index(name="count")
        result_column = "count"
    else:
        if not value_column or value_column not in frame.columns:
            return _failed_tool(
                state,
                "run_calculation",
                "Grouped calculation has no valid value column.",
                {"group_by": group_by, "value_column": value_column},
            )
        temp = frame[[group_by, value_column]].copy()
        temp[value_column] = _numeric_series(temp[value_column])
        temp = temp.dropna(subset=[value_column])
        if aggregation in {"growth", "difference", "ratio"}:
            grouped = _group_period_calculation(
                frame,
                group_by,
                value_column,
                aggregation,
                spec,
            )
        else:
            pandas_agg = aggregation
            if pandas_agg not in {"sum", "mean", "median", "max", "min"}:
                pandas_agg = "sum"
            grouped = (
                temp.groupby(group_by, dropna=False)[value_column]
                .agg(pandas_agg)
                .reset_index()
            )
        result_column = value_column

    sort_by = spec.sort_by if spec.sort_by in grouped.columns else result_column
    grouped = _sort_frame(grouped, sort_by, spec.sort_order).head(spec.limit)
    result_rows = _records(grouped)
    message = _calculation_message(
        aggregation,
        value_column or "rows",
        json.dumps(result_rows, ensure_ascii=False),
        group_by,
        result_rows,
    )
    evidence = frame[
        frame[group_by].astype(str).isin(
            {str(row.get(group_by)) for row in result_rows}
        )
    ].head(30)
    result = ComputeResult(
        value=message,
        intermediate_steps=_plan_steps(spec, len(frame))
        + [f"groupby: {group_by}; aggregation: {aggregation}; groups: {len(grouped)}"],
        cited_cells=_citations_from_frame(table.table_id, evidence, value_column),
        success=not grouped.empty,
        error=None if not grouped.empty else "Grouped calculation returned no rows.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Group, aggregate, sort and limit with pandas.",
                action="run_calculation",
                observation=message,
            )
        ],
    )
    observation = ToolObservation(
        tool_name="run_calculation",
        success=result.success,
        message=message,
        data={
            "operation": aggregation,
            "metric_column": value_column,
            "group_by": group_by,
            "rows_used": len(frame),
            "result_rows": result_rows,
            "top_result": result_rows[0] if result_rows else None,
            "filters": spec.filter_conditions,
        },
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _aggregate_frame(
    frame: pd.DataFrame,
    value_column: str,
    aggregation: str,
    spec: QuerySpec,
) -> tuple[float, pd.DataFrame, str | None]:
    numeric = frame["_numeric_value"]
    if aggregation == "sum":
        return float(numeric.sum()), frame.head(20), None
    if aggregation == "mean":
        return float(numeric.mean()), frame.head(20), None
    if aggregation == "median":
        return float(numeric.median()), frame.head(20), None
    if aggregation in {"max", "min"}:
        ascending = aggregation == "min"
        ranked = frame.sort_values("_numeric_value", ascending=ascending).head(spec.limit)
        return float(ranked.iloc[0]["_numeric_value"]), ranked, None

    baseline_row, target_row = _period_rows(frame, spec)
    baseline = float(baseline_row["_numeric_value"])
    target = float(target_row["_numeric_value"])
    evidence = pd.DataFrame([baseline_row, target_row])
    if aggregation == "difference":
        return target - baseline, evidence, None
    if aggregation == "ratio":
        if baseline == 0:
            raise ValueError("Cannot calculate ratio with a zero baseline.")
        return target / baseline, evidence, "ratio"
    if baseline == 0:
        raise ValueError("Cannot calculate growth with a zero baseline.")
    return (target - baseline) / baseline, evidence, "percent"


def _group_period_calculation(
    frame: pd.DataFrame,
    group_by: str,
    value_column: str,
    aggregation: str,
    spec: QuerySpec,
) -> pd.DataFrame:
    rows = []
    for group_value, group in frame.groupby(group_by, dropna=False):
        working = group.copy()
        working["_numeric_value"] = _numeric_series(working[value_column])
        working = working.dropna(subset=["_numeric_value"])
        if len(working) < 2:
            continue
        baseline_row, target_row = _period_rows(working, spec)
        baseline = float(baseline_row["_numeric_value"])
        target = float(target_row["_numeric_value"])
        if aggregation == "difference":
            value = target - baseline
        elif aggregation == "ratio":
            if baseline == 0:
                continue
            value = target / baseline
        else:
            if baseline == 0:
                continue
            value = (target - baseline) / baseline
        rows.append({group_by: group_value, value_column: value})
    return pd.DataFrame(rows, columns=[group_by, value_column])


def _period_rows(
    frame: pd.DataFrame,
    spec: QuerySpec,
) -> tuple[pd.Series, pd.Series]:
    label_column = spec.x_column or _pick_label_column(frame)

    def find_period(period: str | None) -> pd.Series | None:
        if not period or not label_column or label_column not in frame.columns:
            return None
        matches = frame[
            frame[label_column].astype(str).str.contains(
                re.escape(str(period)),
                case=False,
                na=False,
            )
        ]
        return matches.iloc[0] if not matches.empty else None

    baseline = find_period(spec.baseline_period)
    target = find_period(spec.target_period)
    return (
        baseline if baseline is not None else frame.iloc[0],
        target if target is not None else frame.iloc[-1],
    )


def _generate_chart(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    frame = _prepared_frame(table, spec)
    x_column = spec.x_column or spec.group_by or _pick_label_column(frame)
    y_column = (
        spec.y_column
        or spec.value_column
        or spec.metric
        or _pick_numeric_column(frame)
    )
    if not x_column or not y_column or x_column not in frame or y_column not in frame:
        return _failed_tool(
            state,
            "generate_chart",
            "Could not identify valid x/y columns for the planned chart.",
            {"x_column": x_column, "y_column": y_column},
        )

    chart_frame = frame[[x_column, y_column, "_source_row"]].copy()
    chart_frame[y_column] = _numeric_series(chart_frame[y_column])
    chart_frame = chart_frame.dropna(subset=[y_column])
    aggregation = spec.aggregation
    if aggregation not in {"sum", "mean", "median", "max", "min"}:
        aggregation = "sum"
    if spec.group_by and spec.group_by in frame.columns:
        x_column = spec.group_by
    if chart_frame[x_column].duplicated().any():
        chart_frame = (
            chart_frame.groupby(x_column, dropna=False)[y_column]
            .agg(aggregation)
            .reset_index()
        )
    if spec.sort_by:
        sort_column = (
            spec.sort_by if spec.sort_by in chart_frame.columns else y_column
        )
        chart_frame = _sort_frame(chart_frame, sort_column, spec.sort_order)
    chart_frame = chart_frame.head(spec.limit)
    if chart_frame.empty:
        return _failed_tool(
            state,
            "generate_chart",
            "No numeric rows remain after filtering and aggregation.",
            {"filters": spec.filter_conditions},
        )

    chart_rows = _records(chart_frame.drop(columns=["_source_row"], errors="ignore"))
    source_rows = frame[
        frame[x_column].astype(str).isin(
            {str(row.get(x_column)) for row in chart_rows}
        )
    ].head(30)
    observation = ToolObservation(
        tool_name="generate_chart",
        success=True,
        message=(
            f"Prepared {spec.chart_type} chart using x={x_column}, "
            f"y={y_column}, rows={len(chart_rows)}."
        ),
        data={
            "chart_type": spec.chart_type,
            "x_column": x_column,
            "y_column": y_column,
            "x_axis_label": spec.x_axis_label or x_column,
            "y_axis_label": spec.y_axis_label or y_column,
            "title": spec.chart_title or f"{y_column}（按{x_column}）",
            "rows": chart_rows,
            "filters": spec.filter_conditions,
            "aggregation": aggregation,
            "group_by": spec.group_by,
        },
    )
    result = ComputeResult(
        value=f"已生成 {spec.chart_type} 图，共 {len(chart_rows)} 个数据点。",
        intermediate_steps=_plan_steps(spec, len(frame))
        + [f"chart: {spec.chart_type}; x={x_column}; y={y_column}"],
        cited_cells=_citations_from_frame(table.table_id, source_rows, y_column),
        success=True,
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Filter and aggregate chart data with pandas.",
                action="generate_chart",
                observation=observation.message,
            )
        ],
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _execute_compare(state: AgentState, spec: QuerySpec) -> dict:
    indices = spec.target_table_indices or [spec.target_table_index]
    indices = [
        _safe_table_index(index, state)
        for index in indices
    ]
    indices = list(dict.fromkeys(indices))
    if len(indices) == 1:
        table = state["retrieved_tables"][indices[0]]
        frame = _prepared_frame(table, spec)
        group_by = spec.group_by or spec.x_column or _pick_label_column(frame)
        value_column = (
            spec.value_column
            or spec.y_column
            or spec.metric
            or _pick_numeric_column(frame)
        )
        if not group_by or not value_column:
            return _failed_tool(
                state,
                "execute_table_plan",
                "Comparison needs a category and a numeric value column.",
                {},
            )
        compare_spec = spec.model_copy(
            update={
                "operation": "calculate",
                "group_by": group_by,
                "value_column": value_column,
                "aggregation": spec.aggregation
                if spec.aggregation != "none"
                else "sum",
            }
        )
        shadow_state = {**state, "query_spec": compare_spec}
        return _execute_grouped_calculation(
            shadow_state,
            table,
            frame,
            compare_spec,
            value_column,
            compare_spec.aggregation,
        )

    rows = []
    citations = []
    aggregation = spec.aggregation if spec.aggregation != "none" else "sum"
    for index in indices:
        table = state["retrieved_tables"][index]
        frame = _prepared_frame(table, spec)
        value_column = (
            spec.value_column
            or spec.y_column
            or spec.metric
            or _pick_numeric_column(frame)
        )
        if not value_column or value_column not in frame.columns:
            continue
        numeric = _numeric_series(frame[value_column]).dropna()
        if numeric.empty:
            continue
        if aggregation == "mean":
            value = float(numeric.mean())
        elif aggregation == "max":
            value = float(numeric.max())
        elif aggregation == "min":
            value = float(numeric.min())
        elif aggregation == "count":
            value = float(numeric.count())
        else:
            value = float(numeric.sum())
        rows.append(
            {
                "table": table.title or table.sheet_name,
                "workbook": table.workbook_id,
                "metric": value_column,
                "aggregation": aggregation,
                "value": value,
            }
        )
        citations.extend(_citations_from_frame(table.table_id, frame.head(10), value_column))

    rows.sort(key=lambda row: row["value"], reverse=spec.sort_order == "desc")
    rows = rows[: spec.limit]
    message = f"已比较 {len(rows)} 张表：{json.dumps(rows, ensure_ascii=False)}"
    result = ComputeResult(
        value=message,
        intermediate_steps=_plan_steps(spec, len(rows)),
        cited_cells=citations,
        success=bool(rows),
        error=None if rows else "No comparable numeric columns were found.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Apply the same deterministic aggregation across selected tables.",
                action="execute_table_plan",
                observation=message,
            )
        ],
    )
    observation = ToolObservation(
        tool_name="execute_table_plan",
        success=result.success,
        message=message,
        data={"operation": "compare", "result_rows": rows},
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _prepared_frame(table: Any, spec: QuerySpec) -> pd.DataFrame:
    frame = pd.DataFrame(table.rows)
    if frame.empty:
        return frame
    frame = frame.copy()
    data_start = int(table.metadata.get("data_start_row") or 1)
    frame["_source_row"] = [data_start + index for index in range(len(frame))]
    frame = frame[~frame.apply(_is_summary_row, axis=1)]
    return _apply_filters(frame, spec.filter_conditions)


def _enrich_lookup_spec(
    query: str,
    spec: QuerySpec,
    table: Any,
) -> QuerySpec:
    updates: dict[str, Any] = {}
    if not spec.filter_conditions:
        matches = []
        for column in table.columns:
            for row in table.rows:
                value = row.get(column)
                text = str(value).strip() if value not in (None, "") else ""
                if (
                    len(text) >= 2
                    and _as_number(text) is None
                    and text.lower() in query.lower()
                ):
                    matches.append((len(text), column, value))
        if matches:
            _, column, value = max(matches, key=lambda item: item[0])
            updates["filter_conditions"] = [
                {"column": column, "operator": "==", "value": value}
            ]

    answer_columns = _lookup_answer_columns(spec, table.columns)
    if not answer_columns:
        inferred = _infer_lookup_value_column(query, table.columns)
        answer_columns = [inferred] if inferred else []
    if answer_columns:
        updates["answer_columns"] = answer_columns
        if not spec.value_column:
            updates["value_column"] = answer_columns[0]
        if not spec.metric:
            updates["metric"] = answer_columns[0]
    return spec.model_copy(update=updates) if updates else spec


def _lookup_answer_columns(spec: QuerySpec, columns: list[str]) -> list[str]:
    requested = list(spec.answer_columns)
    if not requested:
        requested = [column for column in (spec.value_column or spec.metric,) if column]
    return list(dict.fromkeys(column for column in requested if column in columns))


def _infer_lookup_value_column(
    query: str,
    columns: list[str],
) -> str | None:
    normalized_query = re.sub(r"\s+", "", query).lower()
    matches = [
        column
        for column in columns
        if re.sub(r"\s+", "", column).lower() in normalized_query
    ]
    if matches:
        return max(matches, key=len)
    return None


def _asks_relationship(query: str) -> bool:
    normalized = query.lower()
    return any(
        term in normalized
        for term in (
            "关系",
            "关联",
            "相关",
            "影响",
            "是否与",
            "relationship",
            "correlation",
            "associated",
            "association",
            "relate",
        )
    )


def _infer_analysis_columns(query: str, columns: list[str]) -> list[str]:
    normalized_query = _normalize_analysis_text(query)
    matched = []
    for column in columns:
        normalized = _normalize_analysis_text(column)
        leaf = _normalize_analysis_text(re.split(r"\s*>\s*", column)[-1])
        if len(normalized) >= 2 and normalized in normalized_query:
            matched.append(column)
        elif len(leaf) >= 2 and leaf in normalized_query:
            matched.append(column)
    ordered = list(dict.fromkeys(matched))
    selected = []
    for column in ordered:
        normalized = _normalize_analysis_text(column)
        containers = [
            _normalize_analysis_text(other)
            for other in ordered
            if normalized != _normalize_analysis_text(other)
            and normalized in _normalize_analysis_text(other)
        ]
        if containers:
            residual_query = normalized_query
            for container in sorted(containers, key=len, reverse=True):
                residual_query = residual_query.replace(container, "")
            if normalized not in residual_query:
                continue
        selected.append(column)
    return selected[:6]


def _normalize_analysis_text(value: Any) -> str:
    return re.sub(r"[\s>_\-:/（）()\[\],，。'\"]+", "", str(value)).lower()


def _apply_filters(
    frame: pd.DataFrame,
    conditions: list[dict[str, Any]],
) -> pd.DataFrame:
    result = frame.copy()
    for condition in _coalesce_alternative_conditions(conditions):
        column = condition.get("column")
        operator = condition.get("operator", "==")
        value = condition.get("value")
        if column not in result.columns:
            continue
        series = result[column]
        numeric = _numeric_series(series)
        if operator == "contains":
            values = value if isinstance(value, list) else [value]
            mask = pd.Series(False, index=series.index)
            for item in values:
                mask |= series.astype(str).str.contains(
                    re.escape(str(item)),
                    case=False,
                    na=False,
                )
        elif operator == "in":
            values = value if isinstance(value, list) else [value]
            normalized = {str(item).strip().lower() for item in values}
            mask = series.astype(str).str.strip().str.lower().isin(normalized)
        elif operator in {">", ">=", "<", "<="}:
            target = _as_number(value)
            if target is None:
                continue
            comparison_numeric = _comparison_numeric_series(series)
            if operator == ">":
                mask = comparison_numeric > target
            elif operator == ">=":
                mask = comparison_numeric >= target
            elif operator == "<":
                mask = comparison_numeric < target
            else:
                mask = comparison_numeric <= target
        elif operator == "!=":
            mask = series.astype(str).str.strip() != str(value).strip()
        else:
            match_mode = condition.get("match_mode", "auto")
            values = value if isinstance(value, list) else [value]
            text_mask = (
                series.astype(str).str.strip().str.casefold().isin(
                    {str(item).strip().casefold() for item in values}
                )
            )
            numeric_targets = {
                target for item in values if (target := _as_number(item)) is not None
            }
            date_targets = {
                target for item in values if (target := _as_date(item)) is not None
            }
            if date_targets:
                date_series = pd.to_datetime(series, errors="coerce").dt.date
                date_mask = date_series.isin(date_targets)
            else:
                date_series = pd.Series(index=series.index, dtype="object")
                date_mask = text_mask
            if match_mode == "date":
                mask = date_mask
            elif match_mode == "exact_text":
                mask = text_mask if text_mask.any() else date_mask
            elif match_mode == "numeric" and numeric_targets:
                mask = numeric.isin(numeric_targets)
            elif text_mask.any():
                mask = text_mask
            elif date_targets and date_series.notna().any():
                mask = date_mask
            elif numeric_targets and numeric.notna().any():
                mask = numeric.isin(numeric_targets)
            else:
                mask = text_mask
        result = result[mask]
    return result


def _coalesce_alternative_conditions(
    conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    alternative_positions: dict[tuple[Any, Any, Any], int] = {}
    for condition in conditions:
        operator = condition.get("operator", "==")
        if operator not in {"==", "contains"}:
            merged.append(condition)
            continue
        key = (
            condition.get("column"),
            operator,
            condition.get("match_mode", "auto"),
        )
        position = alternative_positions.get(key)
        if position is None:
            value = condition.get("value")
            values = value if isinstance(value, list) else [value]
            alternative_positions[key] = len(merged)
            merged.append({**condition, "value": values})
            continue
        existing = merged[position]
        values = list(existing.get("value") or [])
        incoming = condition.get("value")
        incoming_values = incoming if isinstance(incoming, list) else [incoming]
        existing["value"] = list(dict.fromkeys([*values, *incoming_values]))
    return merged


def _summarize_frame(
    table: Any,
    frame: pd.DataFrame,
    spec: QuerySpec,
) -> tuple[str, dict[str, Any]]:
    stats = {}
    for column in frame.columns:
        if column == "_source_row":
            continue
        numeric = _numeric_series(frame[column])
        if numeric.notna().sum() >= 2:
            stats[column] = {
                "count": int(numeric.notna().sum()),
                "min": float(numeric.min()),
                "max": float(numeric.max()),
                "mean": float(numeric.mean()),
            }
    value = (
        f"{table.title or table.sheet_name} 共 {len(frame)} 条数据、"
        f"{len(table.columns)} 个字段；数值字段 {len(stats)} 个。"
    )
    return value, {
        "operation": "summarize",
        "row_count": len(frame),
        "columns": table.columns,
        "numeric_stats": stats,
        "rows": _records(frame.head(min(spec.limit, 10))),
    }


def _failed_tool(
    state: AgentState,
    tool_name: str,
    message: str,
    data: dict[str, Any],
) -> dict:
    result = ComputeResult(success=False, error=message)
    observation = ToolObservation(
        tool_name=tool_name,
        success=False,
        message=message,
        data=data,
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _ask_clarification(state: AgentState, action: ReActAction) -> dict:
    question = action.args.get("question", "请补充更具体的表格范围或分析目标。")
    result = ComputeResult(
        value=question,
        success=False,
        error="clarification_required",
    )
    observation = ToolObservation(
        tool_name="ask_clarification",
        success=False,
        message=question,
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _append_observation(
    state: AgentState,
    observation: ToolObservation,
) -> dict:
    return {
        "tool_observations": [*state.get("tool_observations", []), observation],
        "route_history": [
            *state.get("route_history", []),
            f"execute_action:{observation.tool_name}",
        ],
    }


def _plan_steps(spec: QuerySpec, row_count: int) -> list[str]:
    steps = [
        f"planner: {spec.planner}",
        (
            f"plan confidence: effective={spec.confidence:.3f}, "
            f"planner={spec.planner_confidence}, "
            f"structural={spec.structural_confidence:.3f}"
        ),
        f"selected table index: {spec.target_table_index}",
    ]
    if spec.target_table_indices:
        steps.append(
            f"selected table indices: {spec.target_table_indices}; "
            f"combine mode: {spec.combine_mode}"
        )
    if spec.validation_issues:
        steps.append(
            "plan validation issues: "
            + json.dumps(spec.validation_issues, ensure_ascii=False)
        )
    if spec.filter_conditions:
        steps.append(f"filters: {json.dumps(spec.filter_conditions, ensure_ascii=False)}")
    if spec.group_by:
        steps.append(f"group by: {spec.group_by}")
    if spec.sort_by:
        steps.append(f"sort: {spec.sort_by} {spec.sort_order}")
    steps.append(f"limit: {spec.limit}; rows after filters: {row_count}")
    return steps


def _calculation_message(
    aggregation: str,
    value_column: str,
    value: Any,
    group_by: str | None,
    result_rows: list[dict[str, Any]],
) -> str:
    if group_by:
        top = result_rows[0] if result_rows else {}
        return (
            f"已按 {group_by} 计算 {aggregation}({value_column})，"
            f"返回 {len(result_rows)} 组。首条结果：{json.dumps(top, ensure_ascii=False)}"
        )
    return f"{aggregation}({value_column}) = {value}"


def _citations_from_frame(
    table_id: str,
    frame: pd.DataFrame,
    column: str | None = None,
) -> list[CellCitation]:
    citations = []
    for _, row in frame.head(30).iterrows():
        source_row = int(row.get("_source_row", 0))
        value = row.get(column) if column and column in row else _clean_record(row)
        citations.append(
            CellCitation(
                table_id=table_id,
                row=source_row,
                column=column,
                value=value,
            )
        )
    return citations


def _citations_from_union_frame(
    frame: pd.DataFrame,
    column: str | None = None,
) -> list[CellCitation]:
    citations = []
    for _, row in frame.head(30).iterrows():
        source_row = int(row.get("_source_row", 0))
        value = row.get(column) if column and column in row else _clean_record(row)
        citations.append(
            CellCitation(
                table_id=str(row.get("_source_table_id", "")),
                row=source_row,
                column=column,
                value=value,
            )
        )
    return citations


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_clean_record(row) for _, row in frame.iterrows()]


def _clean_record(row: Any) -> dict[str, Any]:
    values = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    clean = {}
    for key, value in values.items():
        if str(key).startswith("_source_"):
            continue
        if pd.isna(value):
            clean[str(key)] = None
        elif hasattr(value, "item"):
            clean[str(key)] = value.item()
        else:
            clean[str(key)] = value
    return clean


def _sort_frame(frame: pd.DataFrame, column: str, order: str) -> pd.DataFrame:
    result = frame.copy()
    numeric = _numeric_series(result[column])
    if numeric.notna().sum() >= max(1, len(result) // 2):
        result["_sort_value"] = numeric
        result = result.sort_values("_sort_value", ascending=order == "asc")
        return result.drop(columns=["_sort_value"])
    return result.sort_values(column, ascending=order == "asc")


def _numeric_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _comparison_numeric_series(series: pd.Series) -> pd.Series:
    numeric = _numeric_series(series)
    text = series.astype(str).str.strip()
    year_like = pd.to_numeric(
        text.str.extract(r"(?<!\d)((?:19|20)\d{2})(?:年|[-/.])", expand=False),
        errors="coerce",
    )
    datetime_year = pd.to_numeric(series.map(_extract_year), errors="coerce")
    return numeric.fillna(year_like).fillna(datetime_year)


def _extract_year(value: Any) -> int | None:
    year = getattr(value, "year", None)
    if isinstance(year, int) and 1900 <= year <= 2200:
        return year
    match = re.search(r"(?<!\d)((?:19|20)\d{2})(?:年|[-/.])", str(value))
    return int(match.group(1)) if match else None


def _as_date(value: Any) -> Any | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float, bool)):
        return None
    if all(hasattr(value, field) for field in ("year", "month", "day")):
        try:
            return value.date() if hasattr(value, "date") else value
        except (TypeError, ValueError):
            return None
    text = str(value).strip()
    month_name = (
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?"
    )
    if not re.search(r"(?:19|20)\d{2}", text) or not (
        re.search(r"\d{1,2}\s*[月/.-]", text)
        or re.search(month_name, text, flags=re.IGNORECASE)
    ):
        return None
    text = re.sub(r"年\s*", "-", text)
    text = re.sub(r"月\s*", "-", text)
    text = re.sub(r"日", "", text)
    parsed = pd.to_datetime(text, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _pick_numeric_column(frame: pd.DataFrame) -> str | None:
    candidates = []
    for column in frame.columns:
        if column == "_source_row":
            continue
        count = int(_numeric_series(frame[column]).notna().sum())
        if count:
            candidates.append((count, column))
    return max(candidates, default=(0, None))[1]


def _pick_label_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if column == "_source_row":
            continue
        if _numeric_series(frame[column]).notna().sum() < max(1, len(frame) // 2):
            return column
    return next((column for column in frame.columns if column != "_source_row"), None)


def _select_x_column(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not columns:
        return "x"
    for column in columns:
        values = [row.get(column) for row in rows[:12]]
        numbers = [_as_number(value) for value in values]
        numeric_values = [value for value in numbers if value is not None]
        if (
            len(numeric_values) >= 6
            and set(int(value) for value in numeric_values[:12]).issubset(
                set(range(1, 13))
            )
        ):
            return column
    frame = pd.DataFrame(rows)
    return _pick_label_column(frame) or columns[0]


def _select_y_column(
    query: str,
    rows: list[dict[str, Any]],
    columns: list[str],
) -> str:
    if not columns:
        return "y"
    lower_query = query.lower()
    preferred_terms = []
    if "销售" in query or "sale" in lower_query:
        preferred_terms.extend(["销售", "sale", "revenue"])
    if "利润" in query or "profit" in lower_query:
        preferred_terms.extend(["利润", "profit"])
    if "积分" in query or "score" in lower_query:
        preferred_terms.extend(["积分", "score", "总分"])
    if "金额" in query:
        preferred_terms.append("金额")

    numeric_columns = [
        column
        for column in columns
        if sum(_as_number(row.get(column)) is not None for row in rows[:30]) >= 2
    ]
    for term in preferred_terms:
        matches = [
            column for column in numeric_columns if term.lower() in column.lower()
        ]
        if len(matches) == 1:
            return matches[0]
    return numeric_columns[-1] if numeric_columns else columns[-1]


def _select_chart_type(query: str) -> str:
    lower_query = query.lower()
    if "环形" in query or "doughnut" in lower_query or "donut" in lower_query:
        return "doughnut"
    if "饼" in query or "pie" in lower_query:
        return "pie"
    if "雷达" in query or "radar" in lower_query:
        return "radar"
    if "散点" in query or "scatter" in lower_query:
        return "scatter"
    if "折线" in query or "趋势" in query or "line" in lower_query:
        return "line"
    return "bar"


def _infer_aggregation(query: str) -> str:
    lower_query = query.lower()
    if any(term in query for term in ("总和", "合计", "求和")) or "sum" in lower_query:
        return "sum"
    if any(term in query for term in ("平均", "均值")) or any(
        term in lower_query for term in ("average", "mean")
    ):
        return "mean"
    if "中位数" in query or "median" in lower_query:
        return "median"
    if any(term in query for term in ("最高", "最大", "最多", "第一")) or any(
        term in lower_query for term in ("max", "top")
    ):
        return "max"
    if any(term in query for term in ("最低", "最小", "最少")) or "min" in lower_query:
        return "min"
    if any(term in query for term in ("多少个", "数量", "个数")) or "count" in lower_query:
        return "count"
    if any(term in query for term in ("差值", "相差")) or "difference" in lower_query:
        return "difference"
    if any(term in query for term in ("比例", "比值")) or "ratio" in lower_query:
        return "ratio"
    return "growth"


def _infer_limit(query: str) -> int:
    patterns = [
        r"(?:前|top\s*)(\d+)",
        r"(\d+)\s*(?:名|个|条)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query.lower())
        if match:
            return min(max(int(match.group(1)), 1), 100)
    chinese_numbers = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
    match = re.search(r"前([一二两三四五])", query)
    return chinese_numbers.get(match.group(1), 20) if match else 20


def _is_summary_row(row: pd.Series) -> bool:
    text = " ".join(
        str(value).strip().lower()
        for key, value in row.items()
        if key != "_source_row" and value not in (None, "")
    )
    return bool(re.search(r"(^|\s)(合计|总计|小计|total|subtotal|sum)(\s|$)", text))


def _safe_table_index(index: Any, state: AgentState) -> int:
    try:
        value = int(index)
    except (TypeError, ValueError):
        value = 0
    return min(max(value, 0), len(state.get("retrieved_tables", [])) - 1)
