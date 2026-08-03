from __future__ import annotations

import json
import os
import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from tabrec_agent.schemas import (
    ExplorationReport,
    ExplorationRequest,
    ExplorerAction,
    ExplorerObservation,
    MainAgentConfig,
)

from .skill import load_spreadsheet_explorer_skill
from .state import SpreadsheetExplorerState
from .tools import execute_explorer_tool


def prepare_explorer(state: SpreadsheetExplorerState) -> dict:
    return {
        "skill_prompt": load_spreadsheet_explorer_skill(),
        "step": state.get("step", 0),
        "render_count": state.get("render_count", 0),
        "observations": state.get("observations", []),
        "errors": state.get("errors", []),
    }


def decide_explorer_action(state: SpreadsheetExplorerState) -> dict:
    if state.get("report") is not None:
        return {}
    config = state["config"]
    if state.get("step", 0) >= config.explorer_max_steps:
        recovery = _max_step_visual_recovery(state)
        if recovery is not None:
            return {"pending_action": recovery, "errors": state.get("errors", [])}
        return {"report": _default_report(state, bounded=True)}

    if config.planner_provider == "rule":
        action = _fallback_action(state)
        errors = state.get("errors", [])
    else:
        try:
            action = _model_action(state)
        except Exception as error:  # noqa: BLE001
            action = _fallback_action(state)
            errors = [*state.get("errors", []), str(error)]
        else:
            errors = state.get("errors", [])

    action = _normalize_action(action, state)
    if action.tool_name == "finish":
        return {
            "pending_action": action,
            "report": _report_from_finish(action, state),
            "errors": errors,
        }
    return {"pending_action": action, "errors": errors}


def execute_explorer_action(state: SpreadsheetExplorerState) -> dict:
    action = state["pending_action"]
    observation = execute_explorer_tool(
        action,
        state["request"],
        state["config"],
        state.get("observations", []),
        state["skill_prompt"],
    )
    updates: dict[str, Any] = {
        "step": state.get("step", 0) + 1,
        "observations": [*state.get("observations", []), observation],
    }
    if action.tool_name == "render_region" and observation.success:
        updates["render_count"] = state.get("render_count", 0) + 1
    if action.tool_name == "visual_inspect" and observation.success:
        updates["report"] = _report_from_visual(observation, state)
    return updates


def route_after_decision(state: SpreadsheetExplorerState) -> str:
    return "finish" if state.get("report") is not None else "execute"


def route_after_execution(state: SpreadsheetExplorerState) -> str:
    return "finish" if state.get("report") is not None else "continue"


def build_spreadsheet_explorer_graph():
    graph = StateGraph(SpreadsheetExplorerState)
    graph.add_node("prepare", prepare_explorer)
    graph.add_node("decide", decide_explorer_action)
    graph.add_node("execute", execute_explorer_action)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "decide")
    graph.add_conditional_edges(
        "decide",
        route_after_decision,
        {"execute": "execute", "finish": END},
    )
    graph.add_conditional_edges(
        "execute",
        route_after_execution,
        {"continue": "decide", "finish": END},
    )
    return graph.compile()


_EXPLORER_APP = None


def run_spreadsheet_explorer(
    request: ExplorationRequest,
    config: MainAgentConfig,
) -> tuple[ExplorationReport, list[ExplorerObservation], list[str]]:
    global _EXPLORER_APP
    if _EXPLORER_APP is None:
        _EXPLORER_APP = build_spreadsheet_explorer_graph()
    result = _EXPLORER_APP.invoke(
        {"request": request, "config": config},
        config={"recursion_limit": max(16, config.explorer_max_steps * 3 + 10)},
    )
    report = result.get("report") or _default_report(result, bounded=True)
    return report, result.get("observations", []), result.get("errors", [])


def _max_step_visual_recovery(
    state: SpreadsheetExplorerState,
) -> ExplorerAction | None:
    """Give the explorer one inspect/render/vision recovery outside its normal budget."""

    config = state["config"]
    observations = state.get("observations", [])
    if (
        not config.enable_visual_exploration
        or config.explorer_render_max_calls <= 0
        or not _visual_model_available(config)
    ):
        return None

    if not any(item.tool_name == "inspect_region" for item in observations):
        return ExplorerAction(
            tool_name="inspect_region",
            rationale="The normal exploration budget ended; inspect coordinates before the forced render.",
            args={"table_index": _target_index(state["request"])},
        )

    render_attempted = any(
        item.tool_name == "render_region" for item in observations
    )
    if (
        not render_attempted
        and state.get("render_count", 0) < config.explorer_render_max_calls
    ):
        return ExplorerAction(
            tool_name="render_region",
            rationale="The normal exploration budget ended without resolution; force one focused render.",
            args={"table_index": _target_index(state["request"])},
        )

    render_succeeded = any(
        item.tool_name == "render_region" and item.success for item in observations
    )
    visual_attempted = any(
        item.tool_name == "visual_inspect" for item in observations
    )
    if render_succeeded and not visual_attempted:
        return ExplorerAction(
            tool_name="visual_inspect",
            rationale="Use visual semantics once after the forced max-step render.",
            args={"table_index": _target_index(state["request"])},
        )
    return None


def _model_action(state: SpreadsheetExplorerState) -> ExplorerAction:
    config = state["config"]
    if config.planner_provider == "rule":
        raise RuntimeError("Rule-only mode uses deterministic explorer actions")
    from tabrec_agent.integrations.qwen_planner import (
        _extract_json,
        chat_with_qwen,
        planner_available,
    )

    if not planner_available(config):
        raise RuntimeError("Spreadsheet explorer model is unavailable")
    request = state["request"]
    tables = [
        {
            "table_index": index,
            "workbook": table.workbook_id,
            "sheet": table.sheet_name,
            "range": table.cell_range,
            "title": table.title,
            "columns": table.columns,
            "parser_issues": table.metadata.get("parser_issues", []),
        }
        for index, table in enumerate(request.candidate_tables[:8])
    ]
    observations = [
        {
            "tool": item.tool_name,
            "success": item.success,
            "message": item.message,
            "data": _truncate(item.data, 2200),
        }
        for item in state.get("observations", [])[-5:]
    ]
    main_observations = [
        {
            "tool": item.tool_name,
            "success": item.success,
            "message": item.message[:500],
            "data": _truncate(item.data, 1200),
        }
        for item in request.previous_observations[-5:]
    ]
    prompt = f"""
Choose exactly one allowed action. Return JSON only:
{{"tool_name":"inspect_region|profile_grid|search_cells|render_region|visual_inspect|finish",
  "rationale":"...", "args":{{}}}}

For finish, args must contain an ExplorationReport-shaped object with status,
recommended_action, target_table_indices, suggested_header_plan,
suggested_query_spec_patch, premise_conflict, evidence, used_visual_inspection,
confidence, and reason.

Exploration order:
1. Inspect the source worksheet's actual used range and axis snapshot.
2. Infer a coordinate hypothesis: header rows, row-label columns, and data range.
3. For grid-wide max/min/ranking/comparison tasks, call profile_grid with
   data_range, row_label_columns, and column_header_rows. The tool, not the
   model, enumerates and sorts source values.
4. Finish when coordinate evidence supports a plan. Render only if structure
   or semantics remain ambiguous, or repeated replans made no progress.

Do not render before at least one structured inspection. Do not call
visual_inspect before render_region. A render is justified only for layout or
semantic ambiguity, not merely because a filter returned no rows.

profile_grid args example:
{{"table_index":0,"data_range":"B2:M16","row_label_columns":["A"],
  "column_header_rows":[1],"limit":5}}

User question: {request.user_query}
Current plan: {json.dumps(request.current_query_spec.model_dump() if request.current_query_spec else None, ensure_ascii=False, default=str)}
Parser issues: {json.dumps(request.parser_issues, ensure_ascii=False)}
Validation issues: {json.dumps(request.validation_issues, ensure_ascii=False)}
Repair feedback: {request.repair_feedback or "(none)"}
Candidate tables: {json.dumps(tables, ensure_ascii=False, default=str)}
Relevant main-agent observations: {json.dumps(main_observations, ensure_ascii=False, default=str)}
Explorer observations: {json.dumps(observations, ensure_ascii=False, default=str)}
Remaining steps: {config.explorer_max_steps - state.get("step", 0)}
Remaining renders: {config.explorer_render_max_calls - state.get("render_count", 0)}
Replan stalled: {_replan_stalled(request)}
""".strip()
    content = chat_with_qwen(
        [
            {"role": "system", "content": state["skill_prompt"]},
            {"role": "user", "content": prompt},
        ],
        config,
        model=os.environ.get("TABREC_EXPLORER_MODEL", config.explorer_model),
        temperature=0,
        purpose="spreadsheet_explorer_action",
    )
    payload = _extract_json(content)
    return ExplorerAction(
        tool_name=payload.get("tool_name"),
        rationale=str(payload.get("rationale") or "Bounded spreadsheet exploration."),
        args=payload.get("args") if isinstance(payload.get("args"), dict) else {},
    )


def _fallback_action(state: SpreadsheetExplorerState) -> ExplorerAction:
    observations = state.get("observations", [])
    request = state["request"]
    config = state["config"]
    if not any(item.tool_name == "inspect_region" for item in observations):
        return ExplorerAction(
            tool_name="inspect_region",
            rationale="Inspect source cells before making an exploration decision.",
            args={"table_index": _target_index(request)},
        )

    needs_visual = _has_structural_uncertainty(request)
    if (
        needs_visual
        and config.enable_visual_exploration
        and _visual_model_available(config)
        and state.get("render_count", 0) < config.explorer_render_max_calls
        and not any(item.tool_name == "render_region" for item in observations)
    ):
        return ExplorerAction(
            tool_name="render_region",
            rationale="The structured inspection still has layout ambiguity.",
            args={"table_index": _target_index(request)},
        )

    if any(
        item.tool_name == "render_region" and item.success for item in observations
    ) and not any(item.tool_name == "visual_inspect" for item in observations):
        return ExplorerAction(
            tool_name="visual_inspect",
            rationale="Inspect the focused render for layout and entity semantics.",
            args={"table_index": _target_index(request)},
        )

    if request.current_query_spec and request.current_query_spec.operation == "clarify":
        terms = _query_terms(request.user_query)
        if terms and not any(item.tool_name == "search_cells" for item in observations):
            return ExplorerAction(
                tool_name="search_cells",
                rationale="Search explicit query entities before asking the user.",
                args={"table_index": -1, "terms": terms},
            )
    return ExplorerAction(
        tool_name="finish",
        rationale="Structured exploration has collected enough evidence.",
        args=_default_report(state).model_dump(),
    )


def _normalize_action(
    action: ExplorerAction,
    state: SpreadsheetExplorerState,
) -> ExplorerAction:
    observations = state.get("observations", [])
    visual_required = _has_structural_uncertainty(
        state["request"]
    ) and state["config"].enable_visual_exploration and _visual_model_available(
        state["config"]
    )
    inspected = any(item.tool_name == "inspect_region" for item in observations)
    rendered = any(
        item.tool_name == "render_region" and item.success for item in observations
    )
    visually_inspected = any(
        item.tool_name == "visual_inspect" for item in observations
    )
    if not inspected and action.tool_name != "inspect_region":
        return ExplorerAction(
            tool_name="inspect_region",
            rationale="Inspect the source used range and coordinate axes before any conclusion.",
            args={"table_index": _target_index(state["request"])},
        )
    if action.tool_name == "inspect_region" and inspected:
        requested_range = str(action.args.get("range") or "").strip()
        previous_ranges = {
            str(item.data.get("range") or "").strip()
            for item in observations
            if item.tool_name == "inspect_region" and item.success
        }
        repeated_range = not requested_range or requested_range in previous_ranges
        if repeated_range and visual_required and not rendered:
            return ExplorerAction(
                tool_name="render_region",
                rationale=(
                    "The same structured region was already inspected; render once "
                    "instead of repeating a no-progress inspection."
                ),
                args={"table_index": _target_index(state["request"])},
            )
        if repeated_range:
            return ExplorerAction(
                tool_name="finish",
                rationale="The same region was already inspected without new evidence.",
                args=_default_report(state).model_dump(),
            )
    if action.tool_name == "finish" and visual_required and inspected:
        if (
            not rendered
            and state.get("render_count", 0)
            < state["config"].explorer_render_max_calls
        ):
            return ExplorerAction(
                tool_name="render_region",
                rationale="Parser uncertainty requires one focused visual render.",
                args={"table_index": _target_index(state["request"])},
            )
        if rendered and not visually_inspected:
            return ExplorerAction(
                tool_name="visual_inspect",
                rationale="Validate the rendered layout before finishing exploration.",
                args={"table_index": _target_index(state["request"])},
            )
    if action.tool_name == "render_region":
        if not inspected:
            return ExplorerAction(
                tool_name="inspect_region",
                rationale="Structured inspection is required before rendering.",
                args={"table_index": _target_index(state["request"])},
            )
        if state.get("render_count", 0) >= state["config"].explorer_render_max_calls:
            return ExplorerAction(
                tool_name="finish",
                rationale="The visual render budget is exhausted.",
                args=_default_report(state, bounded=True).model_dump(),
            )
    if action.tool_name == "visual_inspect" and not any(
        item.tool_name == "render_region" and item.success for item in observations
    ):
        return ExplorerAction(
            tool_name="inspect_region",
            rationale="A valid render is required before visual inspection.",
            args={"table_index": _target_index(state["request"])},
        )
    if action.tool_name == "search_cells" and not action.args.get("terms"):
        return action.model_copy(
            update={"args": {**action.args, "terms": _query_terms(state["request"].user_query)}}
        )
    return action


def _report_from_finish(
    action: ExplorerAction,
    state: SpreadsheetExplorerState,
) -> ExplorationReport:
    try:
        report = ExplorationReport.model_validate(action.args)
    except Exception:  # noqa: BLE001
        return _default_report(state)
    profile = next(
        (
            item
            for item in reversed(state.get("observations", []))
            if item.tool_name == "profile_grid" and item.success
        ),
        None,
    )
    updates: dict[str, Any] = {}
    if profile and not report.suggested_header_plan:
        updates["suggested_header_plan"] = profile.data.get("structure_plan")
    if profile and not report.evidence:
        updates["evidence"] = [
            {
                "source": "profile_grid",
                "finding": profile.message,
                "data": _truncate(profile.data, 2400),
            }
        ]
    return report.model_copy(update=updates) if updates else report


def _report_from_visual(
    observation: ExplorerObservation,
    state: SpreadsheetExplorerState,
) -> ExplorationReport:
    payload = dict(observation.data)
    payload.setdefault("status", "unresolved")
    payload.setdefault("recommended_action", "replan")
    payload.setdefault("target_table_indices", [_target_index(state["request"])])
    payload.setdefault("evidence", [])
    payload["used_visual_inspection"] = True
    payload.setdefault("confidence", 0.5)
    payload.setdefault("reason", observation.message)
    return ExplorationReport.model_validate(payload)


def _default_report(
    state: SpreadsheetExplorerState,
    *,
    bounded: bool = False,
) -> ExplorationReport:
    request = state["request"]
    observations = state.get("observations", [])
    evidence = [
        {
            "source": item.tool_name,
            "finding": item.message,
            "data": _truncate(item.data, 1600),
        }
        for item in observations
    ]
    requires_replan = bool(
        request.parser_issues
        or request.validation_issues
        or request.repair_feedback
        or (
            request.current_query_spec is not None
            and request.current_query_spec.confidence
            < state["config"].exploration_confidence_threshold
        )
    )
    return ExplorationReport(
        status="unresolved" if requires_replan else "resolved",
        recommended_action="replan" if requires_replan else "keep_plan",
        target_table_indices=[_target_index(request)],
        evidence=evidence,
        used_visual_inspection=any(
            item.tool_name == "visual_inspect" and item.success for item in observations
        ),
        confidence=0.4 if bounded else 0.55 if requires_replan else 0.8,
        reason=(
            "Explorer reached its bounded step limit."
            if bounded
            else "Exploration found unresolved plan or parser issues."
            if requires_replan
            else "Structured evidence supports the current plan."
        ),
    )


def _target_index(request: ExplorationRequest) -> int:
    if not request.candidate_tables:
        return 0
    if request.current_query_spec is None:
        return 0
    return min(
        max(request.current_query_spec.target_table_index, 0),
        len(request.candidate_tables) - 1,
    )


def _has_generic_columns(request: ExplorationRequest) -> bool:
    for table in request.candidate_tables:
        generic = sum(
            bool(re.fullmatch(r"column_\d+(?:_\d+)?", column))
            for column in table.columns
        )
        if table.columns and generic / len(table.columns) >= 0.5:
            return True
    return False


def _has_structural_uncertainty(request: ExplorationRequest) -> bool:
    return bool(
        request.parser_issues
        or _has_generic_columns(request)
        or _replan_stalled(request)
    )


def _replan_stalled(request: ExplorationRequest) -> bool:
    replans = [
        item
        for item in request.previous_observations[-8:]
        if item.tool_name == "replan" and item.success
    ]
    if len(replans) < 2:
        return False
    recent = replans[-2:]
    if all(bool(item.data.get("preserved_previous_plan")) for item in recent):
        return True
    signatures = []
    for item in recent:
        spec = item.data.get("query_spec")
        if not isinstance(spec, dict):
            return False
        comparable = {
            key: value
            for key, value in spec.items()
            if key not in {"confidence", "validation_issues"}
        }
        signatures.append(json.dumps(comparable, sort_keys=True, default=str))
    return len(set(signatures)) == 1


def _visual_model_available(config: MainAgentConfig) -> bool:
    if config.planner_provider == "rule":
        return False
    from tabrec_agent.integrations.qwen_planner import planner_available

    return planner_available(config)


def _query_terms(query: str) -> list[str]:
    quoted = re.findall(r'["“”\']([^"“”\']{2,40})["“”\']', query)
    tokens = re.findall(r"[A-Za-z0-9_-]{3,}|[\u4e00-\u9fff]{2,12}", query)
    stop = {"请问", "哪些", "什么", "怎么", "如何", "表格", "数据", "一下"}
    terms = [value for value in [*quoted, *tokens] if value not in stop]
    return list(dict.fromkeys(terms))[:6]


def _truncate(value: Any, limit: int) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= limit else text[:limit] + "..."
