from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
from langgraph.types import interrupt

from tabrec_agent.analysis_tools import (
    analyze_relationship,
    build_summary_evidence,
    profile_table,
)
from tabrec_agent.header_quality import table_is_suspicious
from tabrec_agent.pandas_sandbox import SandboxValidationError, run_pandas_code
from tabrec_agent.plan_validation import assess_query_spec
from tabrec_agent.schemas import (
    AgentError,
    AgentTraceStep,
    CellCitation,
    ComputeResult,
    ExplorationRequest,
    ExplorationReport,
    ExplorerAction,
    IterativeTaskPlan,
    QuerySpec,
    ReActAction,
    RetrievalDisambiguation,
    TaskRoute,
    TaskPlanStep,
    ToolObservation,
)
from tabrec_agent.state import AgentState
from tabrec_agent.nodes.resolve_retrieval_ambiguity import (
    AGENT_CONTINUE,
    build_table_selection_candidates,
)


INLINE_EXPLORER_TOOLS = {
    "inspect_region",
    "profile_grid",
    "search_cells",
    "render_region",
    "visual_inspect",
}


EXECUTION_MODES = (
    "apply_exploration_report",
    "source_selection",
    "chart_completion",
    "model_controller",
    "repair_from_review",
    "repair_plan",
    "clarify_after_exploration",
    "explore",
    "deterministic",
)


def decide_execution_mode(
    state: AgentState,
    spec: QuerySpec,
    *,
    decision_state: AgentState | None = None,
    source_action: ReActAction | None = None,
) -> str:
    """The single place that decides whether to leave the deterministic plan.

    This used to be spread across three sites that overlapped but disagreed:
    an elif chain that interleaved routing with action construction,
    `_should_use_main_agent_controller`, and `_needs_exploration`. Changing a
    threshold in one silently changed the others, and nothing could state when
    the system leaves the deterministic plan — which is how the retry-budget bug
    survived. The precedence below is the same one the elif chain implemented;
    it is now readable in one place and testable without building an action.

    Note the consequence this makes visible: `model_controller` is evaluated
    before `explore`, and their conditions overlap almost completely, so the
    Explorer subgraph is reachable only when the controller declines. Over the
    full benchmark it was never chosen. That is a policy question to settle
    separately — this function does not change it.
    """
    decision_state = decision_state if decision_state is not None else state
    config = state.get("config")

    if _exploration_report_needs_application(state):
        return "apply_exploration_report"
    if source_action is not None:
        return "source_selection"
    if _should_generate_chart_from_existing_result(state, spec):
        return "chart_completion"
    if _should_use_main_agent_controller(decision_state, spec):
        return "model_controller"

    review = state.get("artifact_review")
    if (
        state.get("repair_feedback")
        and review is not None
        and review.repair_target in {"plan", "chart"}
    ):
        return "repair_from_review"
    if _needs_direct_plan_repair(state, spec):
        return "repair_plan"

    threshold = config.exploration_confidence_threshold if config else 0.6
    if _explorer_was_used(state) and (
        (
            state.get("exploration_report") is not None
            and spec.confidence < threshold
        )
        or _failed_execution_after_explorer(state)
    ):
        return "clarify_after_exploration"
    if _needs_exploration(decision_state, spec):
        return "explore"
    return "deterministic"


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

    step_limit = config.react_max_steps if config else 8
    total_limit = config.react_total_max_steps if config else 16
    if state.get("react_step", 0) > step_limit:
        action = ReActAction(
            tool_name="finish",
            rationale="Reached max ReAct steps for this attempt.",
        )
        return _planned_action(state, action, updates)
    if state.get("react_total_steps", 0) > total_limit:
        action = ReActAction(
            tool_name="finish",
            rationale="Reached the run-wide ReAct step budget.",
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

    source_action = _model_source_action(state, spec)
    review = state.get("artifact_review")
    mode = decide_execution_mode(
        state,
        spec,
        decision_state=decision_state,
        source_action=source_action,
    )
    if mode == "apply_exploration_report":
        report = state["exploration_report"]
        action = _action_from_exploration_report(state, spec, report)
        updates.update(_mark_exploration_report_applied(state, report))
    elif mode == "source_selection":
        action = source_action
    elif mode == "chart_completion":
        target_index = _safe_table_index(spec.target_table_index, state)
        action = ReActAction(
            tool_name="generate_chart",
            rationale=(
                "The visualization task has computed data but no renderable chart "
                "artifact yet. Generate the required chart before finishing."
            ),
            args={"table_index": target_index},
        )
    elif mode == "model_controller":
        action, task_plan, controller_error = _choose_adaptive_plan_action(
            decision_state,
            spec,
        )
        updates["task_plan"] = task_plan
        if controller_error:
            updates["errors"] = [
                *updates.get("errors", state.get("errors", [])),
                AgentError(
                    node="main_react_controller",
                    message=controller_error,
                    detail={"fallback": action.tool_name},
                ),
            ]
    elif mode == "repair_from_review":
        action = ReActAction(
            tool_name="replan",
            rationale=state["repair_feedback"],
        )
    elif mode == "repair_plan":
        action = ReActAction(
            tool_name="replan",
            rationale=(
                "Repair the executable plan without re-inspecting the workbook. "
                + " ".join(spec.validation_issues)
            ).strip(),
        )
    elif mode == "clarify_after_exploration":
        report = state.get("exploration_report")
        action = ReActAction(
            tool_name="ask_clarification",
            rationale="Exploration and one replan could not produce a reliable plan.",
            args={
                "question": (
                    report.premise_conflict
                    if report and report.premise_conflict
                    else spec.source_question
                    if spec.source_question
                    else spec.answer_instruction
                    if spec.answer_instruction
                    else report.reason
                    if report
                    else "当前表格仍无法唯一确定问题，请补充对象、字段或时间范围。"
                )
            },
        )
    elif mode == "explore":
        if config and config.enable_spreadsheet_explorer:
            action, exploration_error, explorer_updates = (
                _plan_inline_explorer_action(decision_state, spec)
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


def _should_generate_chart_from_existing_result(
    state: AgentState,
    spec: QuerySpec,
) -> bool:
    if spec.operation != "visualize":
        return False
    if spec.validation_issues and spec.confidence < 0.6:
        return False
    observations = state.get("tool_observations", [])
    last_data_index = max(
        (
            index
            for index, item in enumerate(observations)
            if item.success
            and item.tool_name
            in {"execute_table_plan", "run_calculation", "run_pandas_sandbox"}
        ),
        default=-1,
    )
    if last_data_index < 0:
        return False
    chart_observations = [
        item
        for item in observations[last_data_index + 1 :]
        if item.tool_name == "generate_chart"
    ]
    return not chart_observations


def _should_use_main_agent_controller(
    state: AgentState,
    spec: QuerySpec,
) -> bool:
    config = state.get("config")
    if (
        state["input"].index_name.startswith("mock")
        or not config
        or config.planner_provider == "rule"
    ):
        return False
    try:
        from tabrec_agent.integrations.qwen_planner import planner_available

        if not planner_available(config):
            return False
    except Exception:  # noqa: BLE001
        return False

    if state.get("task_plan") and state["task_plan"].status == "active":
        return True

    observations = state.get("tool_observations", [])
    execution_failed = any(
        item.tool_name
        in {
            "execute_table_plan",
            "run_calculation",
            "run_pandas_sandbox",
            "generate_chart",
        }
        and not item.success
        for item in observations[-4:]
    )
    threshold = config.exploration_confidence_threshold
    validated_fast_path = bool(
        spec.execution_strategy == "structured"
        and spec.operation != "clarify"
        and spec.confidence >= threshold
        and spec.structural_confidence >= threshold
        and spec.validation_checks
        and all(spec.validation_checks.values())
    )
    if (
        validated_fast_path
        and not state.get("repair_feedback")
        and not execution_failed
    ):
        # Execute a complete deterministic plan first. If execution fails, the
        # next ReAct step can still inspect the workbook and repair the plan.
        return False

    raw_observation_exists = any(
        item.tool_name in INLINE_EXPLORER_TOOLS for item in observations
    )
    target_indices = spec.target_table_indices or [spec.target_table_index]
    target_tables = [
        state["retrieved_tables"][index]
        for index in target_indices
        if isinstance(index, int)
        and 0 <= index < len(state.get("retrieved_tables", []))
    ]
    parser_is_uncertain = any(table_is_suspicious(table) for table in target_tables)
    return bool(
        state.get("repair_feedback")
        or execution_failed
        or raw_observation_exists
        or parser_is_uncertain
        or spec.operation == "compare"
        or spec.operation == "clarify"
        or spec.confidence
        < config.exploration_confidence_threshold
    )


def _choose_main_agent_action(
    state: AgentState,
    spec: QuerySpec,
) -> tuple[ReActAction, str | None]:
    config = state["config"]
    try:
        from tabrec_agent.integrations.qwen_planner import choose_main_agent_action

        return (
            choose_main_agent_action(
                state["input"].contextual_query(),
                spec,
                state["retrieved_tables"],
                state.get("tool_observations", []),
                config,
                repair_feedback=state.get("repair_feedback", ""),
            ),
            None,
        )
    except Exception as error:  # noqa: BLE001
        if _needs_exploration(state, spec):
            return _fallback_exploration_action(state, spec), str(error)
        return _default_action_for_spec(state, spec), str(error)


def execute_react_action(state: AgentState) -> dict:
    action = state["pending_action"]
    if action.tool_name in INLINE_EXPLORER_TOOLS:
        return _execute_inline_explorer_action(state, action)
    if action.tool_name == "inspect_table":
        return _inspect_table(state, action)
    if action.tool_name == "search_cells":
        return _search_cells(state, action)
    if action.tool_name == "derive_dimension":
        return _derive_dimension(state, action)
    if action.tool_name == "replan":
        return _replan(state, action)
    if action.tool_name == "execute_table_plan":
        return _execute_table_plan(state, action)
    if action.tool_name == "run_calculation":
        return _run_calculation(state, action)
    if action.tool_name == "run_pandas_sandbox":
        return _run_pandas_sandbox(state, action)
    if action.tool_name == "generate_chart":
        return _generate_chart(state, action)
    if action.tool_name == "profile_table":
        return _profile_table(state, action)
    if action.tool_name == "analyze_relationship":
        return _analyze_relationship(state, action)
    if action.tool_name == "build_summary_evidence":
        return _build_summary_evidence(state, action)
    if action.tool_name == "ask_user_select_table":
        return _ask_user_select_table(state, action)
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
                planned = plan_query(
                    state["input"].contextual_query(),
                    state["retrieved_tables"],
                    state.get("retrieved_table_cards", []),
                    config,
                    retrieval_hits=state.get("retrieval_hits", []),
                    operation_hint=(
                        state.get("task_route").operation
                        if state.get("task_route")
                        else None
                    ),
                    observations=state.get("tool_observations", []),
                    repair_feedback=state.get("repair_feedback", ""),
                )
                planned = _apply_user_selected_source(state, planned)
                return (
                    assess_query_spec(
                        state["input"].user_query,
                        planned,
                        state["retrieved_tables"],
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
            return _apply_user_selected_source(state, fallback), str(error)
    return (
        _apply_user_selected_source(
            state,
            assess_query_spec(
                state["input"].user_query,
                _rule_query_spec(state),
                state["retrieved_tables"],
            ),
        ),
        None,
    )


def _choose_adaptive_plan_action(
    state: AgentState,
    spec: QuerySpec,
) -> tuple[ReActAction, IterativeTaskPlan, str | None]:
    """Patch persistent task state, then execute one locally justified action."""

    task_plan = state.get("task_plan") or IterativeTaskPlan(
        goal=state["input"].contextual_query(),
        result_contract=spec.answer_instruction,
    )
    try:
        from tabrec_agent.integrations.qwen_planner import choose_adaptive_plan_action

        patch = choose_adaptive_plan_action(
            state["input"].contextual_query(),
            spec,
            task_plan,
            state["retrieved_tables"],
            state.get("tool_observations", []),
            state["config"],
            repair_feedback=state.get("repair_feedback", ""),
        )
        next_action = patch["next_action"]
        action = ReActAction(
            tool_name=next_action["tool_name"],
            rationale=str(next_action.get("rationale") or "Adaptive plan step."),
            args=next_action.get("args") or {},
        )
        return action, _apply_task_plan_patch(task_plan, patch, action), None
    except Exception as error:  # noqa: BLE001
        action, fallback_error = _choose_main_agent_action(state, spec)
        return action, task_plan, f"{error}; fallback: {fallback_error or action.tool_name}"


def _apply_task_plan_patch(
    task_plan: IterativeTaskPlan,
    patch: dict[str, Any],
    action: ReActAction,
) -> IterativeTaskPlan:
    completed_ids = {
        str(item) for item in patch.get("complete_steps", []) if str(item).strip()
    }
    steps = [
        step.model_copy(update={"status": "completed"})
        if step.step_id in completed_ids and step.status != "blocked"
        else step
        for step in task_plan.steps
    ]
    existing_ids = {step.step_id for step in steps}
    for raw_step in patch.get("add_steps", []):
        if not isinstance(raw_step, dict):
            continue
        step_id = str(raw_step.get("step_id") or "").strip()
        if not step_id or step_id in existing_ids:
            continue
        try:
            steps.append(TaskPlanStep.model_validate(raw_step))
            existing_ids.add(step_id)
        except Exception:  # noqa: BLE001
            continue

    next_step_id = str(patch.get("next_action", {}).get("step_id") or "")
    marked = False
    updated_steps: list[TaskPlanStep] = []
    for step in steps:
        should_mark = (
            step.status == "pending"
            and (
                (next_step_id and step.step_id == next_step_id)
                or (not next_step_id and not marked and step.action_type == action.tool_name)
            )
        )
        if should_mark:
            step = step.model_copy(
                update={
                    "status": "in_progress",
                    "tool_name": action.tool_name,
                    "args": action.args,
                }
            )
            marked = True
        updated_steps.append(step)

    facts = list(task_plan.facts)
    for fact in patch.get("new_facts", []):
        fact = str(fact).strip()
        if fact and fact not in facts:
            facts.append(fact)
    status = str(patch.get("status") or "active")
    if status not in {"active", "completed", "blocked"}:
        status = "active"
    return task_plan.model_copy(
        update={
            "result_contract": str(
                patch.get("result_contract") or task_plan.result_contract
            ),
            "facts": facts,
            "steps": updated_steps,
            "iteration": task_plan.iteration + 1,
            "status": status,
        }
    )


def _model_source_action(
    state: AgentState,
    spec: QuerySpec,
) -> ReActAction | None:
    config = state.get("config")
    if (
        not config
        or not config.enable_retrieval_disambiguation
        or config.retrieval_disambiguation_strategy != "model"
        or state["input"].oracle_workbook_paths
    ):
        return None

    if _selected_source_observation(state) is not None:
        return None

    if spec.source_action == "clarify_query" or spec.operation == "clarify":
        return ReActAction(
            tool_name="ask_clarification",
            rationale=spec.reason or "The user query lacks a required business constraint.",
            args={
                "question": spec.source_question
                or spec.answer_instruction
                or "请补充更具体的对象、指标或时间范围。"
            },
        )

    if spec.source_action == "explore_table":
        source_inspections = [
            item
            for item in state.get("tool_observations", [])
            if item.tool_name == "inspect_table"
            and item.success
            and item.data.get("purpose") == "source_decision"
        ]
        if len(source_inspections) >= config.max_source_explorations:
            return ReActAction(
                tool_name="ask_clarification",
                rationale=(
                    "The bounded source inspection did not resolve the missing scope."
                ),
                args={
                    "question": spec.source_question
                    or spec.answer_instruction
                    or "我已经检查了最可能的表格，但仍缺少具体对象、型号、指标或时间范围，请补充后再查询。"
                },
            )
        table_index = _safe_table_index(spec.target_table_index, state)
        return ReActAction(
            tool_name="inspect_table",
            rationale=spec.reason or "Inspect the most likely table before choosing.",
            args={"table_index": table_index, "purpose": "source_decision"},
        )

    if spec.source_action != "ask_user_select_table":
        return None
    if state.get("user_intervention_count", 0) >= config.max_user_interventions:
        return None

    available_ids = {table.table_id for table in state.get("retrieved_tables", [])}
    candidate_ids = [
        table_id
        for table_id in spec.source_candidate_table_ids
        if table_id in available_ids
    ]
    if len(candidate_ids) < 2:
        return None
    return ReActAction(
        tool_name="ask_user_select_table",
        rationale=spec.reason or "Multiple data sources remain materially plausible.",
        args={
            "question": spec.source_question or "这次问题应该使用哪张表？",
            "candidate_table_ids": candidate_ids,
        },
    )


def _selected_source_observation(state: AgentState) -> ToolObservation | None:
    return next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name == "user_table_selection" and item.success
        ),
        None,
    )


def _apply_user_selected_source(
    state: AgentState,
    spec: QuerySpec,
) -> QuerySpec:
    observation = _selected_source_observation(state)
    if observation is None:
        return spec
    selected_table_id = str(observation.data.get("selected_table_id") or "")
    selected_index = next(
        (
            index
            for index, table in enumerate(state.get("retrieved_tables", []))
            if table.table_id == selected_table_id
        ),
        None,
    )
    if selected_index is None:
        return spec
    return spec.model_copy(
        update={
            "target_table_index": selected_index,
            "target_table_indices": [selected_index],
            "target_table_ids": [selected_table_id],
            "combine_mode": "single",
            "source_action": "use_table",
            "source_candidate_table_ids": [],
        }
    )


def _needs_exploration(state: AgentState, spec: QuerySpec) -> bool:
    if state["input"].index_name.startswith("mock"):
        return False
    config = state.get("config")
    threshold = config.exploration_confidence_threshold if config else 0.6
    if state.get("repair_feedback"):
        return True
    model_owns_source_decision = bool(
        config and config.retrieval_disambiguation_strategy == "model"
    )
    if spec.operation == "clarify":
        return True
    if spec.confidence < threshold and (
        not model_owns_source_decision or spec.structural_confidence < threshold
    ):
        return True
    if state.get("exploration_report") is None:
        target_indices = spec.target_table_indices or [spec.target_table_index]
        for index in target_indices:
            if not isinstance(index, int) or not 0 <= index < len(state.get("retrieved_tables", [])):
                continue
            if table_is_suspicious(state["retrieved_tables"][index]):
                return True
    failed = [
        item
        for item in state.get("tool_observations", [])
        if item.tool_name
        in {
            "execute_table_plan",
            "run_calculation",
            "run_pandas_sandbox",
            "generate_chart",
        }
        and not item.success
    ]
    return bool(failed)


def _needs_direct_plan_repair(state: AgentState, spec: QuerySpec) -> bool:
    config = state.get("config")
    if (
        state["input"].index_name.startswith("mock")
        or not config
        or config.planner_provider == "rule"
    ):
        return False
    repair_checks = {
        "pandas_sandbox_code_valid",
        "comparison_periods_present",
        "periods_present",
        "comparison_dataframe_steps_valid",
        "dataframe_steps_valid",
    }
    if any(
        check in spec.validation_checks and not spec.validation_checks[check]
        for check in repair_checks
    ):
        return True
    return any(
        item.tool_name == "run_pandas_sandbox" and not item.success
        for item in state.get("tool_observations", [])[-2:]
    )


def _explorer_was_used(state: AgentState) -> bool:
    return any(
        item.tool_name in INLINE_EXPLORER_TOOLS
        for item in state.get("tool_observations", [])
    )


def _failed_execution_after_explorer(state: AgentState) -> bool:
    observations = state.get("tool_observations", [])
    explorer_index = next(
        (
            index
            for index in range(len(observations) - 1, -1, -1)
            if observations[index].tool_name
            in INLINE_EXPLORER_TOOLS
        ),
        None,
    )
    if explorer_index is None:
        return False
    return any(
        item.tool_name
        in {
            "execute_table_plan",
            "run_calculation",
            "run_pandas_sandbox",
            "generate_chart",
        }
        and not item.success
        for item in observations[explorer_index + 1 :]
    )


def _plan_inline_explorer_action(
    state: AgentState,
    spec: QuerySpec,
) -> tuple[ReActAction, str | None, dict[str, Any]]:
    from tabrec_agent.exploration.graph import (
        decide_explorer_action,
        prepare_explorer,
    )

    request = _exploration_request(state, spec)
    explorer_state = _inline_explorer_state(state, request)
    explorer_state.update(prepare_explorer(explorer_state))
    try:
        decision = decide_explorer_action(explorer_state)
    except Exception as error:  # noqa: BLE001
        return _fallback_exploration_action(state, spec), str(error), {}

    errors = decision.get("errors", [])
    updates: dict[str, Any] = {}
    report = decision.get("report")
    if report is not None:
        updates["exploration_report"] = report
        updates.update(_mark_exploration_report_applied(state, report))
        action = _action_from_exploration_report(state, spec, report)
    else:
        explorer_action = decision["pending_action"]
        action = ReActAction(
            tool_name=explorer_action.tool_name,
            rationale=explorer_action.rationale,
            args=explorer_action.args,
        )
        updates["route_history"] = [
            *state.get("route_history", []),
            f"explorer_skill:{explorer_action.tool_name}",
        ]
    return action, errors[-1] if errors else None, updates


def _execute_inline_explorer_action(
    state: AgentState,
    action: ReActAction,
) -> dict[str, Any]:
    from tabrec_agent.exploration.graph import (
        execute_explorer_action,
        prepare_explorer,
    )

    spec = state.get("query_spec")
    request = _exploration_request(state, spec)
    explorer_state = _inline_explorer_state(state, request)
    explorer_state.update(prepare_explorer(explorer_state))
    explorer_state["pending_action"] = ExplorerAction(
        tool_name=action.tool_name,
        rationale=action.rationale,
        args=action.args,
    )
    result = execute_explorer_action(explorer_state)
    observations = result.get("observations", explorer_state["observations"])
    observation = observations[-1]
    observation_data = {**observation.data, "explorer_skill": True}
    if (
        observation.tool_name == "inspect_region"
        and observation.success
        and observation.data.get("rows")
    ):
        raw_index = sum(
            item.tool_name == "inspect_region"
            and item.success
            and bool(item.data.get("rows"))
            for item in state.get("tool_observations", [])
        )
        observation_data["sandbox_views"] = {
            "wide": f"raw_region_{raw_index}",
            "long": f"raw_cells_{raw_index}",
        }
    main_observation = ToolObservation(
        tool_name=observation.tool_name,
        success=observation.success,
        message=observation.message,
        data=observation_data,
    )
    updates: dict[str, Any] = {
        **_append_observation(state, main_observation),
        "explorer_observations": observations,
    }
    if result.get("report") is not None:
        updates["exploration_report"] = result["report"]
    return updates


def _exploration_request(
    state: AgentState,
    spec: QuerySpec | None,
) -> ExplorationRequest:
    parser_issues = []
    for index, table in enumerate(state.get("retrieved_tables", [])):
        parser_issues.extend(
            f"table[{index}]:{issue}"
            for issue in table.metadata.get("parser_issues", [])
        )
    return ExplorationRequest(
        user_query=state["input"].contextual_query(),
        candidate_tables=state.get("retrieved_tables", []),
        current_query_spec=spec,
        parser_issues=parser_issues,
        validation_issues=spec.validation_issues if spec else [],
        previous_observations=state.get("tool_observations", []),
        repair_feedback=state.get("repair_feedback", ""),
    )


def _inline_explorer_state(
    state: AgentState,
    request: ExplorationRequest,
) -> dict[str, Any]:
    observations = state.get("explorer_observations", [])
    return {
        "request": request,
        "config": state["config"],
        "step": len(observations),
        "render_count": sum(
            item.tool_name == "render_region" and item.success
            for item in observations
        ),
        "observations": observations,
        "errors": [],
    }


def _exploration_report_needs_application(state: AgentState) -> bool:
    if state.get("exploration_report") is None:
        return False
    observations = state.get("tool_observations", [])
    latest_explorer = max(
        (
            index
            for index, item in enumerate(observations)
            if item.tool_name in INLINE_EXPLORER_TOOLS
        ),
        default=-1,
    )
    latest_applied = max(
        (
            index
            for index, item in enumerate(observations)
            if item.tool_name == "exploration_report_applied"
        ),
        default=-1,
    )
    return latest_explorer > latest_applied


def _mark_exploration_report_applied(
    state: AgentState,
    report: ExplorationReport,
) -> dict[str, Any]:
    marker = ToolObservation(
        tool_name="exploration_report_applied",
        success=report.status == "resolved",
        message=report.reason,
        data={"report": report.model_dump(), "explorer_skill": True},
    )
    return {
        "tool_observations": [*state.get("tool_observations", []), marker],
        "route_history": [
            *state.get("route_history", []),
            f"explorer_skill_report:{report.recommended_action}",
        ],
    }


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
    if (
        spec.execution_strategy == "pandas_sandbox"
        and spec.pandas_code
        and state.get("config")
        and state["config"].enable_pandas_sandbox
    ):
        if any(
            item.tool_name == "run_pandas_sandbox" and item.success
            for item in observations
        ):
            return ReActAction(
                tool_name="finish",
                rationale="The bounded Pandas sandbox already produced a result.",
            )
        return ReActAction(
            tool_name="run_pandas_sandbox",
            rationale="Execute the validated complex DataFrame plan in the sandbox.",
            args={
                "table_index": target_index,
                "table_indices": spec.target_table_indices or [target_index],
            },
        )
    if spec.dataframe_steps and spec.dataframe_steps[-1].type in {
        "aggregate",
        "select",
    }:
        tool_name = (
            "run_calculation"
            if spec.operation == "calculate"
            else "execute_table_plan"
        )
        if any(item.tool_name == tool_name and item.success for item in observations):
            return ReActAction(
                tool_name="finish",
                rationale="The deterministic DataFrame plan already succeeded.",
            )
        return ReActAction(
            tool_name=tool_name,
            rationale="Execute the validated DataFrame plan with deterministic tools.",
            args={
                "table_index": target_index,
                "table_indices": spec.target_table_indices or [target_index],
            },
        )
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
    expected = (
        "run_pandas_sandbox"
        if spec.execution_strategy == "pandas_sandbox" and spec.pandas_code
        else {
        "visualize": "generate_chart",
        "calculate": "run_calculation",
        "lookup": "execute_table_plan",
        "compare": "execute_table_plan",
        "summarize": "execute_table_plan",
        }.get(spec.operation)
    )
    execution_tools = {
        "execute_table_plan",
        "run_calculation",
        "run_pandas_sandbox",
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
    source_column = str(action.args.get("source_column") or "")
    column_values = (
        [
            {
                "row": index,
                "value": row.get(source_column),
            }
            for index, row in enumerate(table.rows)
            if row.get(source_column) not in (None, "")
        ][:100]
        if source_column in table.columns
        else []
    )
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
            "purpose": action.args.get("purpose"),
            "source_column": source_column,
            "column_values": column_values,
        },
    )
    updates = _append_observation(state, observation)
    if action.args.get("purpose") == "source_decision":
        updates["query_spec"] = None
    return updates


def _derive_dimension(state: AgentState, action: ReActAction) -> dict:
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    source_column = str(action.args.get("source_column") or "")
    target_dimension = str(action.args.get("target_dimension") or "")
    if source_column not in table.columns:
        return _failed_tool(
            state,
            "derive_dimension",
            f"Source column is unavailable: {source_column}",
            {"table_index": table_index, "target_dimension": target_dimension},
        )

    data_start = int(table.metadata.get("data_start_row") or 1)
    items = [
        {
            "id": index,
            "source_value": row.get(source_column),
            "source_row": data_start + index,
        }
        for index, row in enumerate(table.rows)
        if row.get(source_column) not in (None, "")
    ]
    try:
        from tabrec_agent.integrations.qwen_planner import derive_dimension_values

        derived = derive_dimension_values(
            user_query=state["input"].contextual_query(),
            source_column=source_column,
            target_dimension=target_dimension,
            items=items,
            config=state["config"],
        )
    except Exception as error:  # noqa: BLE001
        return _failed_tool(
            state,
            "derive_dimension",
            f"Could not derive {target_dimension}: {error}",
            {
                "table_index": table_index,
                "source_column": source_column,
                "target_dimension": target_dimension,
            },
        )

    source_by_id = {item["id"]: item for item in items}
    rows: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for item in derived:
        source = source_by_id.get(item["id"], {})
        value = item.get("normalized_value")
        confidence = float(item.get("confidence") or 0.0)
        if not value or confidence < 0.65:
            unresolved.append(str(item.get("source_value") or ""))
        rows.append(
            {
                "_source_row": source.get("source_row"),
                "_source_table_id": table.table_id,
                source_column: item.get("source_value"),
                target_dimension: value,
                "派生线索": item.get("location_mention"),
                "派生依据": item.get("basis"),
                "派生置信度": confidence,
                "派生说明": item.get("reason"),
            }
        )
    coverage = (len(rows) - len(unresolved)) / len(rows) if rows else 0.0
    success = bool(rows) and coverage >= 0.8
    message = (
        f"Derived {target_dimension} for {len(rows) - len(unresolved)}/{len(rows)} "
        f"rows (coverage={coverage:.1%})."
    )
    derived_view_index = sum(
        1
        for item in state.get("tool_observations", [])
        if item.tool_name == "derive_dimension" and item.success
    )
    derived_view = f"derived_dimension_{derived_view_index}"
    observation = ToolObservation(
        tool_name="derive_dimension",
        success=success,
        message=message,
        data={
            "table_index": table_index,
            "table_id": table.table_id,
            "source_column": source_column,
            "target_dimension": target_dimension,
            "derived_view": derived_view,
            "coverage": round(coverage, 4),
            "rows": rows,
            "unresolved_values": unresolved,
            "minimum_confidence": 0.65,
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
        repair_feedback = " ".join(
            value
            for value in (
                state.get("repair_feedback", ""),
                action.rationale,
            )
            if value
        )
        candidate, planner_error = _create_query_spec(
            {
                **state,
                "query_spec": None,
                "repair_feedback": repair_feedback,
            }
        )
    except Exception as error:  # noqa: BLE001
        return _failed_tool(
            state,
            "replan",
            f"Could not revise the plan: {error}",
            {},
        )

    candidate_is_better = bool(
        previous_spec
        and len(candidate.validation_issues) < len(previous_spec.validation_issues)
    )
    keep_previous = bool(
        previous_spec
        and not candidate_is_better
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
    if spec.operation == "compare" and spec.aggregation in {
        "growth",
        "difference",
        "ratio",
    }:
        return _execute_compare(state, spec)
    if spec.dataframe_steps and spec.dataframe_steps[-1].type in {
        "aggregate",
        "select",
    }:
        return _execute_dataframe_calculation(state, action, spec)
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
    if spec.dataframe_steps:
        return _execute_dataframe_calculation(state, action, spec)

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


def _run_pandas_sandbox(state: AgentState, action: ReActAction) -> dict:
    spec = state["query_spec"]
    config = state.get("config")
    if not config or not config.enable_pandas_sandbox:
        return _failed_tool(
            state,
            "run_pandas_sandbox",
            "Pandas sandbox is disabled by configuration.",
            {},
        )

    action_code = _clean_action_code(action.args.get("code"))
    code = action_code or spec.pandas_code
    if not code:
        return _failed_tool(
            state,
            "run_pandas_sandbox",
            "Pandas sandbox code is empty.",
            {"operation": "pandas_sandbox"},
        )

    requested_indices = action.args.get("table_indices")
    table_indices = (
        requested_indices
        if isinstance(requested_indices, list) and requested_indices
        else spec.target_table_indices
    ) or [
        _safe_table_index(action.args.get("table_index", spec.target_table_index), state)
    ]
    table_indices = list(
        dict.fromkeys(_safe_table_index(index, state) for index in table_indices)
    )
    frames: list[pd.DataFrame] = []
    sandbox_tables: dict[str, list[dict[str, Any]]] = {}
    sandbox_aliases: dict[str, str] = {}
    for position, table_index in enumerate(table_indices):
        table = state["retrieved_tables"][table_index]
        frame = _prepared_frame(
            table,
            spec,
            apply_plan_filters=not bool(action_code),
        )
        frame["_source_table_id"] = table.table_id
        frame["来源工作簿"] = _workbook_name(table.workbook_id)
        frame["来源工作表"] = table.sheet_name
        frame["来源行"] = frame["_source_row"]
        frames.append(frame)
        canonical_name = f"table_{position}"
        sandbox_tables[canonical_name] = frame.to_dict(orient="records")
        sandbox_aliases[table.table_id] = canonical_name

    raw_catalog = _materialize_raw_region_tables(
        state,
        sandbox_tables,
        sandbox_aliases,
    )
    derived_catalog = _materialize_derived_dimension_tables(
        state,
        sandbox_tables,
        sandbox_aliases,
    )
    code = _normalize_sandbox_table_references(code, sandbox_tables)
    combined = (
        pd.concat(frames, ignore_index=True, sort=False)
        if frames
        else pd.DataFrame()
    )
    if combined.empty and not raw_catalog:
        return _failed_tool(
            state,
            "run_pandas_sandbox",
            "No parsed rows or inspected workbook regions are available.",
            {"filters": spec.filter_conditions, "table_indices": table_indices},
        )

    try:
        sandbox_result = run_pandas_code(
            code,
            sandbox_tables,
            aliases=sandbox_aliases,
            timeout_seconds=config.pandas_sandbox_timeout_seconds,
        )
    except SandboxValidationError as error:
        return _failed_tool(
            state,
            "run_pandas_sandbox",
            str(error),
            {
                "operation": "pandas_sandbox",
                "table_indices": table_indices,
                "available_tables": list(sandbox_tables),
                "available_columns": list(combined.columns),
                "code_preview": code[:4000],
                "error_type": "validation",
            },
        )
    if not sandbox_result.success:
        return _failed_tool(
            state,
            "run_pandas_sandbox",
            sandbox_result.error or "Pandas sandbox execution failed.",
            {
                "operation": "pandas_sandbox",
                "table_indices": table_indices,
                "available_columns": list(combined.columns),
                "available_tables": list(sandbox_tables),
                "code_preview": code[:4000],
                "error_type": "execution",
            },
        )

    result_rows = sandbox_result.result_rows
    evidence_frame = pd.DataFrame.from_records(sandbox_result.evidence_rows)
    has_lineage = bool(
        not evidence_frame.empty
        and {"_source_table_id", "_source_row"}.issubset(evidence_frame.columns)
    )
    if not has_lineage:
        evidence_frame = (
            combined.head(min(spec.limit, 20)).copy()
            if not combined.empty
            else pd.DataFrame.from_records(sandbox_result.result_rows)
        )
    evidence_rows = _records(evidence_frame)
    citations = _citations_from_union_frame(evidence_frame)
    message = _sandbox_result_message(result_rows)
    derived_dimension_used = action.args.get("derived_dimension")
    if not derived_dimension_used:
        latest_derivation = next(
            (
                item
                for item in reversed(state.get("tool_observations", []))
                if item.tool_name == "derive_dimension" and item.success
            ),
            None,
        )
        derived_dimension_used = (
            latest_derivation.data.get("target_dimension")
            if latest_derivation
            else None
        )
    derived_source_rows = 0
    derived_unique_entities = 0
    duplicates_removed = 0
    if derived_dimension_used:
        derived_observation = next(
            (
                item
                for item in reversed(state.get("tool_observations", []))
                if item.tool_name == "derive_dimension"
                and item.success
                and item.data.get("target_dimension") == derived_dimension_used
            ),
            None,
        )
        derived_source_rows = len(derived_observation.data.get("rows") or []) if derived_observation else 0
        source_column = str(
            derived_observation.data.get("source_column") or ""
        ) if derived_observation else ""
        deduplicated_entities = bool(
            action.args.get("deduplicate_entities")
            or (
                spec.aggregation == "count"
                and re.search(r"\bdrop_duplicates\s*\(", code)
            )
        )
        if deduplicated_entities and source_column:
            source_values = [
                str(row.get(source_column)).strip()
                for row in (derived_observation.data.get("rows") or [])
                if row.get(source_column) not in (None, "")
            ]
            derived_unique_entities = len(set(source_values))
            duplicates_removed = max(0, derived_source_rows - derived_unique_entities)
            message += (
                f" 原始记录 {derived_source_rows} 条，按实体去重后 "
                f"{derived_unique_entities} 条，移除重复记录 {duplicates_removed} 条。"
            )
    observation = ToolObservation(
        tool_name="run_pandas_sandbox",
        success=bool(result_rows),
        message=message,
        data={
            "operation": "pandas_sandbox",
            "table_indices": table_indices,
            "tables_used": len(table_indices),
            "rows_used": len(combined),
            "available_tables": list(sandbox_tables),
            "raw_regions_used": raw_catalog,
            "derived_dimensions": derived_catalog,
            "derived_dimension_used": derived_dimension_used,
            "source_rows": derived_source_rows,
            "unique_entities": derived_unique_entities,
            "duplicates_removed": duplicates_removed,
            "result_type": sandbox_result.result_type,
            "result_rows": result_rows,
            "evidence_rows": evidence_rows,
            "evidence_fallback": not has_lineage,
            "truncated": sandbox_result.truncated,
            "code_preview": code[:1200],
            "code_source": "action" if action_code else "query_spec",
        },
    )
    trace = [
        AgentTraceStep(
            step=state.get("react_step", 0),
            thought="Execute a validated read-only Pandas program in a bounded process.",
            action="run_pandas_sandbox",
            observation=message,
        )
    ]
    result = ComputeResult(
        value=message,
        intermediate_steps=_plan_steps(spec, len(combined))
        + [
            f"pandas sandbox: {sandbox_result.result_type}; tables={len(table_indices)}",
            f"result rows: {len(result_rows)}; truncated={sandbox_result.truncated}",
        ],
        cited_cells=citations,
        success=bool(result_rows),
        error=None if result_rows else "Pandas sandbox returned no result rows.",
        trace=trace,
    )

    if spec.operation == "visualize":
        planned_x = spec.x_column or spec.group_by
        planned_y = spec.y_column or spec.value_column or spec.metric
        x_column, y_column = _resolve_sandbox_chart_columns(
            state,
            spec,
            result_rows,
        )
        if (
            x_column
            and y_column
            and result_rows
            and all(x_column in row and y_column in row for row in result_rows)
        ):
            semantic_x = _semantic_sandbox_chart_label(
                state,
                spec,
                x_column,
                axis="x",
            )
            semantic_y = _semantic_sandbox_chart_label(
                state,
                spec,
                y_column,
                axis="y",
            )
            chart_rows = [
                {
                    **row,
                    semantic_x: row.get(x_column),
                    semantic_y: row.get(y_column),
                }
                for row in result_rows
            ]
            chart_observation = ToolObservation(
                tool_name="generate_chart",
                success=True,
                message=(
                    f"Prepared {spec.chart_type} chart from Pandas sandbox output "
                    f"using x={semantic_x}, y={semantic_y}."
                ),
                data={
                    "chart_type": spec.chart_type,
                    "x_column": semantic_x,
                    "y_column": semantic_y,
                    "x_axis_label": (
                        spec.x_axis_label if x_column == planned_x else semantic_x
                    )
                    or semantic_x,
                    "y_axis_label": (
                        spec.y_axis_label if y_column == planned_y else semantic_y
                    )
                    or semantic_y,
                    "title": spec.chart_title or f"{semantic_y}（按{semantic_x}）",
                    "rows": chart_rows,
                    "source": "pandas_sandbox",
                    "aggregation": spec.aggregation,
                    "derived_dimension": derived_dimension_used,
                    "source_rows": derived_source_rows,
                    "unique_entities": derived_unique_entities,
                    "duplicates_removed": duplicates_removed,
                },
            )
            result.value = f"已生成 {spec.chart_type} 图，共 {len(result_rows)} 个数据点。"
            updates = {
                "tool_observations": [
                    *state.get("tool_observations", []),
                    observation,
                    chart_observation,
                ],
                "route_history": [
                    *state.get("route_history", []),
                    "execute_action:run_pandas_sandbox",
                    "execute_action:generate_chart",
                ],
                "compute_result": result,
            }
            task_plan = _task_plan_after_observation(state, observation)
            if task_plan:
                task_plan = _task_plan_after_observation(
                    {**state, "task_plan": task_plan},
                    chart_observation,
                )
                updates["task_plan"] = task_plan.model_copy(
                    update={"status": "completed"}
                )
            return updates

    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _resolve_sandbox_chart_columns(
    state: AgentState,
    spec: QuerySpec,
    result_rows: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Resolve chart axes after Pandas code has renamed or derived columns."""

    if not result_rows:
        return None, None
    columns = [
        str(column)
        for column in result_rows[0]
        if not str(column).startswith("_source_")
    ]
    if not columns:
        return None, None

    planned_x = spec.x_column or spec.group_by
    planned_y = spec.y_column or spec.value_column or spec.metric
    x_column = planned_x if planned_x in columns else None
    y_column = planned_y if planned_y in columns else None
    query = state["input"].user_query.lower()

    numeric_columns = []
    for column in columns:
        values = pd.Series([row.get(column) for row in result_rows])
        if pd.to_numeric(values, errors="coerce").notna().any():
            numeric_columns.append(column)

    if y_column is None:
        ratio_requested = any(
            token in query for token in ("占比", "比例", "百分比", "百分之", "%")
        )
        if ratio_requested:
            y_column = next(
                (
                    column
                    for column in numeric_columns
                    if any(token in column for token in ("占比", "比例", "百分比", "%"))
                ),
                None,
            )
        if y_column is None:
            y_column = max(
                numeric_columns,
                key=lambda column: (
                    sum(1 for char in column if char.strip() and char in query),
                    columns.index(column),
                ),
                default=None,
            )

    if x_column is None:
        dimension_tokens = (
            "月份",
            "日期",
            "年份",
            "季度",
            "班级",
            "姓名",
            "名称",
            "类别",
            "项目",
            "地区",
            "城市",
            "产品",
        )
        x_column = next(
            (
                column
                for token in dimension_tokens
                if token in query
                for column in columns
                if column != y_column and token in column
            ),
            None,
        )
        if x_column is None:
            x_column = next(
                (column for column in columns if column != y_column),
                None,
            )

    if x_column == y_column:
        x_column = next(
            (column for column in columns if column != y_column),
            None,
        )
    return x_column, y_column


def _semantic_sandbox_chart_label(
    state: AgentState,
    spec: QuerySpec,
    column: str,
    *,
    axis: str,
) -> str:
    generic = {"x", "y", "label", "labels", "category", "categories", "value", "values"}
    if column.lower() not in generic:
        return column

    query = state["input"].user_query.lower()
    planned_label = spec.x_axis_label if axis == "x" else spec.y_axis_label
    if (
        planned_label
        and str(planned_label).lower() not in generic
        and not re.fullmatch(r"(?:column|unnamed)_?\d+|\d+", str(planned_label), re.I)
    ):
        return str(planned_label)

    if axis == "x":
        dimensions = (
            (("月份", "每月", "月度"), "月份"),
            (("季度",), "季度"),
            (("年份", "年度", "每年"), "年份"),
            (("日期", "每天", "每日"), "日期"),
            (("班级",), "班级"),
            (("城市",), "城市"),
            (("地区", "区域"), "地区"),
            (("产品", "商品"), "产品"),
            (("项目",), "项目"),
        )
        return next(
            (
                label
                for tokens, label in dimensions
                if any(token in query for token in tokens)
            ),
            "类别",
        )

    ratio_requested = any(
        token in query for token in ("占比", "比例", "百分比", "百分之", "%")
    )
    metrics = (
        "营业利润",
        "营业收入",
        "营收",
        "销售额",
        "销售",
        "利润",
        "收入",
        "成本",
        "费用",
        "数量",
        "金额",
        "积分",
    )
    metric = next((token for token in metrics if token in query), "数值")
    return f"{metric}占比(%)" if ratio_requested else metric


def _sandbox_result_message(result_rows: list[dict[str, Any]]) -> str:
    if not result_rows:
        return "Pandas 沙箱没有返回结果。"
    visible_rows = [
        {
            str(key): value
            for key, value in row.items()
            if not str(key).startswith("_source_")
        }
        for row in result_rows
    ]
    if len(visible_rows) == 1 and len(visible_rows[0]) == 1:
        key, value = next(iter(visible_rows[0].items()))
        return f"{key}：{value}"
    return "分析结果：" + json.dumps(
        visible_rows,
        ensure_ascii=False,
        default=str,
    )


def _clean_action_code(value: Any) -> str:
    code = str(value or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code, flags=re.IGNORECASE)
        code = re.sub(r"\s*```$", "", code)
    return code.strip()


def _normalize_sandbox_table_references(
    code: str,
    sandbox_tables: dict[str, list[dict[str, Any]]],
) -> str:
    """Accept artifact names as variables while keeping one canonical table API."""

    normalized = code
    for name in sorted(sandbox_tables, key=len, reverse=True):
        if not re.fullmatch(r"(?:derived_dimension|raw_region|raw_cells)_\d+", name):
            continue
        normalized = re.sub(
            rf"(?<![\"'])\b{re.escape(name)}\b(?![\"'])",
            f'tables["{name}"]',
            normalized,
        )
    return normalized


def _materialize_raw_region_tables(
    state: AgentState,
    sandbox_tables: dict[str, list[dict[str, Any]]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    raw_index = 0
    for observation in state.get("tool_observations", []):
        if (
            observation.tool_name != "inspect_region"
            or not observation.success
            or not observation.data.get("rows")
        ):
            continue
        data = observation.data
        table_index = _safe_table_index(data.get("table_index", 0), state)
        table = state["retrieved_tables"][table_index]
        wide_rows: list[dict[str, Any]] = []
        cell_rows: list[dict[str, Any]] = []
        for row_payload in data.get("rows", []):
            if not isinstance(row_payload, dict):
                continue
            excel_row = row_payload.get("row")
            wide_row: dict[str, Any] = {
                "_excel_row": excel_row,
                "_source_row": excel_row,
                "_source_table_id": table.table_id,
                "_source_sheet": data.get("sheet") or table.sheet_name,
            }
            cells = row_payload.get("cells", [])
            if not isinstance(cells, list):
                continue
            for cell in cells:
                if not isinstance(cell, dict):
                    continue
                coordinate = str(cell.get("coordinate") or "")
                match = re.fullmatch(r"([A-Z]+)(\d+)", coordinate.upper())
                if not match:
                    continue
                column = match.group(1)
                value = cell.get("value")
                formula = cell.get("formula")
                wide_row[column] = value
                if formula not in (None, ""):
                    wide_row[f"{column}_formula"] = formula
                cell_rows.append(
                    {
                        "_coordinate": coordinate,
                        "_excel_row": excel_row,
                        "_excel_column": column,
                        "value": value,
                        "formula": formula,
                        "_source_row": excel_row,
                        "_source_table_id": table.table_id,
                        "_source_sheet": data.get("sheet") or table.sheet_name,
                    }
                )
            if len(wide_row) > 4:
                wide_rows.append(wide_row)
        if not wide_rows and not cell_rows:
            continue

        views = data.get("sandbox_views") or {}
        wide_name = str(views.get("wide") or f"raw_region_{raw_index}")
        long_name = str(views.get("long") or f"raw_cells_{raw_index}")
        sandbox_tables[wide_name] = wide_rows
        sandbox_tables[long_name] = cell_rows
        aliases[f"{table.table_id}:raw:{raw_index}"] = wide_name
        catalog.append(
            {
                "wide": wide_name,
                "long": long_name,
                "table_index": table_index,
                "sheet": data.get("sheet") or table.sheet_name,
                "range": data.get("range"),
                "rows": len(wide_rows),
                "cells": len(cell_rows),
            }
        )
        raw_index += 1
    return catalog


def _materialize_derived_dimension_tables(
    state: AgentState,
    sandbox_tables: dict[str, list[dict[str, Any]]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    index = 0
    for observation in state.get("tool_observations", []):
        if (
            observation.tool_name != "derive_dimension"
            or not observation.success
            or not observation.data.get("rows")
        ):
            continue
        name = str(observation.data.get("derived_view") or f"derived_dimension_{index}")
        sandbox_tables[name] = observation.data["rows"]
        table_id = str(observation.data.get("table_id") or "")
        target = str(observation.data.get("target_dimension") or "")
        if table_id and target:
            aliases[f"{table_id}:derived:{target}"] = name
        catalog.append(
            {
                "name": name,
                "table_index": observation.data.get("table_index"),
                "source_column": observation.data.get("source_column"),
                "target_dimension": target,
                "coverage": observation.data.get("coverage"),
                "rows": len(observation.data["rows"]),
            }
        )
        index += 1
    return catalog


def _execute_dataframe_calculation(
    state: AgentState,
    action: ReActAction,
    spec: QuerySpec,
) -> dict:
    table_indices = spec.target_table_indices or [
        _safe_table_index(action.args.get("table_index", spec.target_table_index), state)
    ]
    table_indices = list(
        dict.fromkeys(_safe_table_index(index, state) for index in table_indices)
    )
    frames: list[pd.DataFrame] = []
    for table_index in table_indices:
        table = state["retrieved_tables"][table_index]
        frame = _prepared_frame(table, spec)
        frame["_source_table_id"] = table.table_id
        frame["来源工作簿"] = _workbook_name(table.workbook_id)
        frame["来源工作表"] = table.sheet_name
        frame["来源行"] = frame["_source_row"]
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    if combined.empty:
        return _failed_tool(
            state,
            "run_calculation",
            "No rows remain after applying the planned filters.",
            {"filters": spec.filter_conditions, "table_indices": table_indices},
        )

    working = combined
    candidate_evidence = combined
    derived_columns: list[str] = []
    terminal_step = None
    metric_units: dict[str, str] = {}
    try:
        for step in spec.dataframe_steps:
            if step.type == "derive":
                working = working.copy()
                working[step.output_column] = _execute_derive_step(working, step)
                derived_columns.append(step.output_column)
            elif step.type == "filter":
                working = _execute_filter_step(working, step)
            elif step.type == "rank":
                candidate_evidence = working.copy()
                working = _execute_rank_step(working, step)
            else:
                terminal_step = step
        if terminal_step is None:
            raise ValueError("DataFrame plan has no aggregate/select step.")
        if terminal_step.type == "aggregate":
            result_rows, metric_units = _execute_aggregate_step(working, terminal_step)
        else:
            result_rows = _execute_select_step(working, terminal_step)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return _failed_tool(
            state,
            "run_calculation",
            str(error),
            {
                "operation": "dataframe_plan",
                "table_indices": table_indices,
                "available_columns": list(combined.columns),
            },
        )

    if terminal_step.type == "aggregate":
        group_by = terminal_step.group_by
        message = _dataframe_calculation_message(
            result_rows,
            group_by,
            metric_units,
        )
    else:
        group_by = []
        message = "比较结果：" + json.dumps(
            result_rows,
            ensure_ascii=False,
            default=str,
        )
    evidence = _dataframe_result_evidence(
        working,
        candidate_evidence,
        derived_columns,
        spec.limit,
    )
    citations = _citations_from_union_frame(evidence)
    evidence_rows = _records(evidence)
    result = ComputeResult(
        value=message,
        intermediate_steps=_plan_steps(spec, len(combined))
        + [
            f"derive: {', '.join(derived_columns) or 'none'}",
            (
                f"terminal {terminal_step.type} over {len(working)} selected rows"
            ),
        ],
        cited_cells=citations,
        success=bool(result_rows),
        error=None if result_rows else "DataFrame aggregation returned no rows.",
        trace=[
            AgentTraceStep(
                step=state.get("react_step", 0),
                thought="Execute a bounded multi-step DataFrame plan over all selected rows.",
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
            "operation": "dataframe_plan",
            "table_indices": table_indices,
            "tables_used": len(table_indices),
            "rows_used": len(combined),
            "rows_selected": len(working),
            "derived_columns": derived_columns,
            "metric_units": metric_units,
            "group_by": group_by,
            "result_rows": result_rows,
            "evidence_rows": evidence_rows,
            "filters": spec.filter_conditions,
        },
    )
    return {
        **_append_observation(state, observation),
        "compute_result": result,
    }


def _execute_derive_step(frame: pd.DataFrame, step: Any) -> pd.Series:
    if step.left_column not in frame.columns:
        raise ValueError(f"Derived column source is unavailable: {step.left_column}")
    left = frame[step.left_column]
    if step.operator == "is_null":
        return left.isna()
    if step.operator == "not_null":
        return left.notna()

    if step.right_column:
        if step.right_column not in frame.columns:
            raise ValueError(
                f"Derived column source is unavailable: {step.right_column}"
            )
        right: Any = frame[step.right_column]
    else:
        right = step.value

    if step.operator in {"eq", "ne", "gt", "gte", "lt", "lte", "contains"}:
        return _dataframe_comparison_mask(
            left,
            right,
            step.operator,
            step.normalize,
            frame.index,
        )

    left_numeric = _numeric_operand(left)
    right_numeric = _numeric_operand(right, index=frame.index)
    if step.operator == "add":
        return left_numeric + right_numeric
    if step.operator == "subtract":
        return left_numeric - right_numeric
    if step.operator == "multiply":
        return left_numeric * right_numeric
    if step.operator == "divide":
        if isinstance(right_numeric, pd.Series):
            right_numeric = right_numeric.mask(right_numeric == 0)
        elif right_numeric == 0:
            raise ValueError("Cannot divide by zero in a derived column.")
        return left_numeric / right_numeric
    raise ValueError(f"Unsupported derive operator: {step.operator}")


def _execute_filter_step(frame: pd.DataFrame, step: Any) -> pd.DataFrame:
    if step.column not in frame.columns:
        raise ValueError(f"Filter column is unavailable: {step.column}")
    left = frame[step.column]
    if step.operator == "truthy":
        mask = _truthy_series(left)
    elif step.operator == "falsy":
        mask = ~_truthy_series(left)
    else:
        if step.right_column:
            if step.right_column not in frame.columns:
                raise ValueError(f"Filter column is unavailable: {step.right_column}")
            right: Any = frame[step.right_column]
        else:
            right = step.value
        mask = _dataframe_comparison_mask(
            left,
            right,
            step.operator,
            step.normalize,
            frame.index,
        )
    return frame[mask.fillna(False)].copy()


def _execute_rank_step(frame: pd.DataFrame, step: Any) -> pd.DataFrame:
    if step.by not in frame.columns:
        raise ValueError(f"Rank column is unavailable: {step.by}")
    if frame.empty:
        return frame.copy()
    mode = _resolve_dataframe_mode(frame[step.by], None, step.normalize)
    ranked = frame.copy()
    ranked["_rank_value"] = _normalize_dataframe_operand(frame[step.by], mode)
    ranked = ranked[ranked["_rank_value"].notna()].sort_values(
        "_rank_value",
        ascending=step.order == "asc",
        kind="mergesort",
    )
    if ranked.empty:
        raise ValueError(f"Rank column has no comparable values: {step.by}")
    if not step.keep_ties or len(ranked) <= step.limit:
        return ranked.head(step.limit).drop(columns=["_rank_value"])
    threshold = ranked.iloc[step.limit - 1]["_rank_value"]
    mask = (
        ranked["_rank_value"] <= threshold
        if step.order == "asc"
        else ranked["_rank_value"] >= threshold
    )
    return ranked[mask].drop(columns=["_rank_value"])


def _execute_select_step(frame: pd.DataFrame, step: Any) -> list[dict[str, Any]]:
    missing = [column for column in step.columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Select columns are unavailable: {missing}")
    selected = frame[step.columns]
    if step.distinct:
        selected = selected.drop_duplicates()
    return _records(selected.head(step.limit))


def _dataframe_comparison_mask(
    left: pd.Series,
    right: Any,
    operator: str,
    requested_mode: str,
    index: pd.Index,
) -> pd.Series:
    if operator == "in":
        values = right if isinstance(right, list) else [right]
        mode = _resolve_dataframe_mode(left, values, requested_mode)
        normalized_left = _normalize_dataframe_operand(left, mode)
        normalized_values = {
            _normalize_dataframe_operand(value, mode) for value in values
        }
        return normalized_left.isin(normalized_values)

    mode = _resolve_dataframe_mode(left, right, requested_mode)
    left_value = _normalize_dataframe_operand(left, mode)
    right_value = _normalize_dataframe_operand(right, mode)
    if operator == "contains":
        if isinstance(right_value, pd.Series):
            return pd.Series(
                [
                    str(needle) in str(haystack)
                    for haystack, needle in zip(left_value, right_value)
                ],
                index=index,
            )
        return left_value.astype(str).str.contains(
            str(right_value),
            regex=False,
            na=False,
        )
    if operator == "eq":
        return left_value.eq(right_value).fillna(False)
    if operator == "ne":
        return left_value.ne(right_value).fillna(True)
    if operator == "gt":
        return left_value.gt(right_value).fillna(False)
    if operator == "gte":
        return left_value.ge(right_value).fillna(False)
    if operator == "lt":
        return left_value.lt(right_value).fillna(False)
    if operator == "lte":
        return left_value.le(right_value).fillna(False)
    raise ValueError(f"Unsupported comparison operator: {operator}")


def _resolve_dataframe_mode(left: pd.Series, right: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    non_empty = left[left.notna() & left.astype(str).str.strip().ne("")]
    if non_empty.empty:
        return "text"
    numeric = _numeric_series(non_empty).notna().sum()
    if numeric == len(non_empty):
        return "number"
    dates = non_empty.map(_as_date).notna().sum()
    if dates == len(non_empty):
        return "date"
    return "text"


def _normalize_dataframe_operand(value: Any, mode: str) -> Any:
    if isinstance(value, pd.Series):
        if mode == "exact":
            return value
        if mode == "number":
            return _numeric_series(value)
        if mode == "date":
            return pd.to_datetime(value.map(_as_date), errors="coerce")
        return value.map(_canonical_dataframe_value)
    if mode == "exact":
        return value
    if mode == "number":
        return _as_number(value)
    if mode == "date":
        parsed = _as_date(value)
        return pd.to_datetime(parsed, errors="coerce")
    return _canonical_dataframe_value(value)


def _truthy_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False)
    normalized = series.astype(str).str.strip().str.casefold()
    return normalized.isin({"true", "1", "yes", "y", "是", "正确", "通过"})


def _canonical_dataframe_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip().casefold()
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text.replace(",", "")):
        number = float(text.replace(",", ""))
        return str(int(number)) if number.is_integer() else f"{number:g}"
    return text


def _numeric_operand(value: Any, index: pd.Index | None = None) -> Any:
    if isinstance(value, pd.Series):
        return _numeric_series(value)
    number = _as_number(value)
    if number is None:
        raise ValueError(f"Value is not numeric: {value!r}")
    if index is None:
        return number
    return pd.Series(number, index=index, dtype="float64")


def _execute_aggregate_step(
    frame: pd.DataFrame,
    step: Any,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    metric_units = {metric.name: metric.unit for metric in step.metrics}
    if not step.group_by:
        return [
            {
                metric.name: _aggregate_metric(frame, metric)
                for metric in step.metrics
            }
        ], metric_units

    missing = [column for column in step.group_by if column not in frame.columns]
    if missing:
        raise ValueError(f"Group-by columns are unavailable: {missing}")
    group_key: Any = step.group_by[0] if len(step.group_by) == 1 else step.group_by
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_key, dropna=False, sort=False):
        key_values = (keys,) if len(step.group_by) == 1 else keys
        row = dict(zip(step.group_by, key_values))
        row.update(
            {
                metric.name: _aggregate_metric(group, metric)
                for metric in step.metrics
            }
        )
        rows.append(row)
    return rows, metric_units


def _aggregate_metric(frame: pd.DataFrame, metric: Any) -> int | float:
    if metric.operator == "count" and not metric.column:
        return int(len(frame))
    if not metric.column or metric.column not in frame.columns:
        raise ValueError(f"Metric column is unavailable: {metric.column}")
    series = frame[metric.column]
    if metric.operator == "count":
        return int(series.notna().sum())
    if metric.operator == "nunique":
        return int(series.nunique(dropna=True))
    numeric = (
        series.astype("float64")
        if pd.api.types.is_bool_dtype(series.dtype)
        else _numeric_series(series)
    ).dropna()
    if numeric.empty:
        raise ValueError(f"Metric column has no numeric values: {metric.column}")
    if metric.operator == "sum":
        return float(numeric.sum())
    if metric.operator == "mean":
        return float(numeric.mean())
    if metric.operator == "min":
        return float(numeric.min())
    if metric.operator == "max":
        return float(numeric.max())
    raise ValueError(f"Unsupported metric operator: {metric.operator}")


def _dataframe_calculation_message(
    rows: list[dict[str, Any]],
    group_by: list[str],
    metric_units: dict[str, str],
) -> str:
    def render(name: str, value: Any) -> str:
        if name in group_by:
            return f"{name}={value}"
        unit = metric_units.get(name, "number")
        if unit == "percent":
            return f"{name}={float(value) * 100:.2f}%"
        if unit == "count":
            return f"{name}={int(value)}"
        if isinstance(value, float):
            return f"{name}={value:.4g}"
        return f"{name}={value}"

    rendered = ["，".join(render(name, value) for name, value in row.items()) for row in rows]
    if group_by:
        return f"已完成 {len(rows)} 组统计：" + "；".join(rendered)
    return rendered[0] if rendered else "没有可用的聚合结果。"


def _dataframe_result_evidence(
    selected: pd.DataFrame,
    candidates: pd.DataFrame,
    derived_columns: list[str],
    limit: int,
) -> pd.DataFrame:
    evidence_limit = min(max(limit, 1), 20)
    frame = pd.concat([selected, candidates], axis=0)
    frame = frame.loc[~frame.index.duplicated(keep="first")]
    false_rows = pd.DataFrame()
    boolean_columns = [
        column
        for column in derived_columns
        if column in frame.columns and pd.api.types.is_bool_dtype(frame[column].dtype)
    ]
    if boolean_columns:
        false_rows = frame[~frame[boolean_columns[0]]].head(evidence_limit)
    if len(false_rows) >= evidence_limit:
        return false_rows
    remaining = frame.drop(index=false_rows.index, errors="ignore").head(
        evidence_limit - len(false_rows)
    )
    return pd.concat([false_rows, remaining])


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
        return round(target - baseline, 12), evidence, None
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
    if (
        spec.validation_checks.get("province_dimension_available") is False
        or spec.validation_checks.get("province_dimension_preserved") is False
    ):
        return _failed_tool(
            state,
            "generate_chart",
            "Cannot generate a province chart without a verified province dimension.",
            {"validation_issues": spec.validation_issues},
        )
    table_index = _safe_table_index(action.args.get("table_index", 0), state)
    table = state["retrieved_tables"][table_index]
    frame = _prepared_frame(table, spec)
    x_column = spec.group_by or spec.x_column or _pick_label_column(frame)
    y_column = (
        spec.y_column
        or spec.value_column
        or spec.metric
        or _pick_numeric_column(frame)
    )
    is_count_chart = spec.aggregation == "count"
    if (
        not x_column
        or x_column not in frame
        or (not is_count_chart and (not y_column or y_column not in frame))
    ):
        return _failed_tool(
            state,
            "generate_chart",
            "Could not identify valid x/y columns for the planned chart.",
            {"x_column": x_column, "y_column": y_column},
        )

    aggregation = "count" if is_count_chart else spec.aggregation
    if is_count_chart:
        chart_frame = frame[[x_column, "_source_row"]].copy()
        chart_frame = chart_frame.dropna(subset=[x_column])
        chart_frame = (
            chart_frame.groupby(x_column, dropna=False)
            .size()
            .reset_index(name="count")
        )
        y_column = "count"
    else:
        chart_frame = frame[[x_column, y_column, "_source_row"]].copy()
        chart_frame[y_column] = _numeric_series(chart_frame[y_column])
        chart_frame = chart_frame.dropna(subset=[y_column])
    if aggregation not in {"count", "sum", "mean", "median", "max", "min"}:
        aggregation = "sum"
    if not is_count_chart and chart_frame[x_column].duplicated().any():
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
        cited_cells=_citations_from_frame(
            table.table_id,
            source_rows,
            x_column if is_count_chart else y_column,
        ),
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
    if spec.aggregation in {"growth", "difference", "ratio"}:
        return _run_calculation(state, state["pending_action"])
    if spec.dataframe_steps:
        return _execute_dataframe_calculation(state, state["pending_action"], spec)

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


def _prepared_frame(
    table: Any,
    spec: QuerySpec,
    *,
    apply_plan_filters: bool = True,
) -> pd.DataFrame:
    frame = pd.DataFrame(table.rows)
    if frame.empty:
        return frame
    frame = frame.copy()
    data_start = int(table.metadata.get("data_start_row") or 1)
    frame["_source_row"] = [data_start + index for index in range(len(frame))]
    frame = frame[~frame.apply(_is_summary_row, axis=1)]
    return (
        _apply_filters(frame, spec.filter_conditions)
        if apply_plan_filters
        else frame
    )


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


def _ask_user_select_table(state: AgentState, action: ReActAction) -> dict:
    config = state.get("config")
    limit = config.retrieval_disambiguation_max_candidates if config else 3
    requested_ids = {
        str(table_id)
        for table_id in action.args.get("candidate_table_ids", [])
        if table_id
    }
    candidates = [
        candidate
        for candidate in build_table_selection_candidates(
            state.get("retrieval_hits", []),
            state.get("retrieved_table_cards", []),
            state.get("retrieved_tables", []),
            limit=limit,
        )
        if not requested_ids or candidate.table_id in requested_ids
    ]
    if len(candidates) < 2:
        observation = ToolObservation(
            tool_name="user_table_selection",
            success=True,
            message="Fewer than two valid source candidates remain; Agent will continue.",
            data={"agent_continue": True, "reason": "insufficient_candidates"},
        )
        return {
            **_append_observation(state, observation),
            "query_spec": None,
            "user_intervention_count": state.get("user_intervention_count", 0) + 1,
        }

    selection = interrupt(
        {
            "kind": "table_selection",
            "decision_source": "planner",
            "question": action.args.get("question") or "这次问题应该使用哪张表？",
            "reason": action.rationale,
            "candidates": [candidate.model_dump() for candidate in candidates],
            "allow_agent_continue": True,
        }
    )
    selected_table_id = _selected_table_id(selection)
    candidate_ids = {candidate.table_id for candidate in candidates}
    agent_continue = selected_table_id not in candidate_ids
    if agent_continue:
        selected_table_id = ""

    selected_index = next(
        (
            index
            for index, table in enumerate(state.get("retrieved_tables", []))
            if table.table_id == selected_table_id
        ),
        None,
    )
    observation = ToolObservation(
        tool_name="user_table_selection",
        success=True,
        message=(
            "User asked the Agent to continue choosing the source."
            if agent_continue
            else f"User selected table {selected_table_id}."
        ),
        data={
            "selected_table_id": selected_table_id or None,
            "selected_table_index": selected_index,
            "agent_continue": agent_continue,
            "question": action.args.get("question") or "",
        },
    )
    disambiguation = RetrievalDisambiguation(
        required=False,
        reason=action.rationale,
        candidates=candidates,
        selected_table_id=selected_table_id or None,
        resolution="agent_continue" if agent_continue else "user_selected",
    )
    return {
        **_append_observation(state, observation),
        "query_spec": None,
        "compute_result": None,
        "retrieval_disambiguation": disambiguation,
        "user_intervention_count": state.get("user_intervention_count", 0) + 1,
    }


def _selected_table_id(selection: Any) -> str:
    if isinstance(selection, dict):
        return str(selection.get("selected_table_id") or AGENT_CONTINUE)
    if isinstance(selection, str):
        return selection
    return AGENT_CONTINUE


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
    updates = {
        "tool_observations": [*state.get("tool_observations", []), observation],
        "route_history": [
            *state.get("route_history", []),
            f"execute_action:{observation.tool_name}",
        ],
    }
    task_plan = _task_plan_after_observation(state, observation)
    if task_plan:
        updates["task_plan"] = task_plan
    return updates


def _task_plan_after_observation(
    state: AgentState,
    observation: ToolObservation,
) -> IterativeTaskPlan | None:
    """Record one tool result without discarding prior facts or artifacts."""

    task_plan = state.get("task_plan")
    if not task_plan:
        return None
    matched = False
    steps: list[TaskPlanStep] = []
    for step in task_plan.steps:
        if not matched and step.status == "in_progress":
            step = step.model_copy(
                update={
                    "status": "completed" if observation.success else "blocked",
                    "tool_name": observation.tool_name,
                    "observation": observation.message,
                }
            )
            matched = True
        steps.append(step)
    facts = list(task_plan.facts)
    fact = f"{observation.tool_name}: {observation.message}"
    if fact not in facts:
        facts.append(fact)
    artifacts = list(task_plan.artifacts)
    artifacts.append(
        {
            "tool": observation.tool_name,
            "success": observation.success,
            "data": _compact_task_artifact(observation),
        }
    )
    return task_plan.model_copy(
        update={
            "facts": facts,
            "artifacts": artifacts[-16:],
            "steps": steps,
            "status": "active" if observation.success else task_plan.status,
        }
    )


def _compact_task_artifact(observation: ToolObservation) -> dict[str, Any]:
    data = observation.data
    keys = {
        "table_index", "table_id", "columns", "source_column",
        "target_dimension", "derived_view", "coverage", "unresolved_values",
        "available_tables", "result_rows", "evidence_rows", "chart_type",
        "x_column", "y_column", "title", "rows",
    }
    return {key: data.get(key) for key in keys if key in data}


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
    numeric = pd.to_numeric(cleaned, errors="coerce")
    # Accept a single numeric value followed by a textual unit (for example
    # "230套" or "20.748 kg/m"). Composite dimensions and dates still fail
    # because their suffix contains another digit or starts with an operator.
    unit_values = cleaned.str.extract(
        r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*[^\d+\-.,/×xX*].*$",
        expand=False,
    )
    return numeric.fillna(pd.to_numeric(unit_values, errors="coerce"))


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
    cleaned = str(value).replace(",", "").replace("%", "").strip()
    parenthesized = re.fullmatch(r"\((.*)\)", cleaned)
    if parenthesized:
        cleaned = f"-{parenthesized.group(1)}"
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        match = re.fullmatch(
            r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*[^\d+\-.,/×xX*].*",
            cleaned,
        )
        return float(match.group(1)) if match else None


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
