from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tabrec_agent.integrations.qwen_planner import (
    _extract_json,
    chat_with_qwen,
    planner_available,
)
from tabrec_agent.langchain_baseline import run_langchain_agent_on_tables
from tabrec_agent.metrics import record_llm_call
from tabrec_agent.schemas import (
    AgentError,
    AgentTraceStep,
    ComputeResult,
    FinalAnswer,
    IterativeTaskPlan,
    PlanStageReport,
    TaskPlanStep,
)
from tabrec_agent.state import AgentState

from .langchain_react import _observation, _source_citations
from .source_selector import selected_source_tables


def create_pro_task_plan(state: AgentState) -> dict[str, Any]:
    """Create a coarse, persistent plan for Pro without prescribing tool calls."""

    existing = state.get("task_plan")
    if existing and existing.status == "active":
        return {"route_history": [*state.get("route_history", []), "pro_plan_reused"]}

    tables = selected_source_tables(state)
    query = state["input"].contextual_query()
    config = state["config"]
    plan: IterativeTaskPlan
    error_message = ""
    if not config.pro_hierarchical_plan_enabled:
        plan = _fallback_plan(query, state)
    else:
        try:
            if not planner_available(config):
                raise RuntimeError("hierarchical planner unavailable")
            raw = _request_initial_plan(query, tables, state)
            plan = _validate_initial_plan(raw, query, config.pro_plan_max_stages)
        except Exception as error:  # noqa: BLE001
            error_message = f"{type(error).__name__}: {error}"
            plan = _fallback_plan(query, state)

    updates: dict[str, Any] = {
        "task_plan": plan,
        "pro_plan_revision_count": 0,
        "pro_stage_report": None,
        "route_history": [
            *state.get("route_history", []),
            "pro_plan_created" if not error_message else "pro_plan_fallback",
        ],
    }
    if error_message:
        updates["errors"] = [
            *state.get("errors", []),
            AgentError(node="create_pro_task_plan", message=error_message),
        ]
    return updates


def run_pro_plan_stage(state: AgentState) -> dict[str, Any]:
    """Give one coarse plan stage to a local stock ReAct loop."""

    plan = state.get("task_plan")
    tables = selected_source_tables(state)
    if not plan or not tables:
        return _stage_failure(state, "No active Pro plan or selected source table.")
    step = _next_runnable_step(plan)
    if step is None:
        return _stage_failure(state, "The Pro plan has no runnable stage.")

    plan = _mark_in_progress(plan, step.step_id)
    final_stage = _is_final_stage(plan, step.step_id)
    try:
        context_text = ""
        if not state.get("react_messages"):
            context_text = (
                state.get("rag_context").context_text if state.get("rag_context") else ""
            )
        run = run_langchain_agent_on_tables(
            state["input"].contextual_query(),
            tables,
            config=state["config"],
            context_text=context_text,
            prior_messages=state.get("react_messages") or [],
            session_snapshot=state.get("react_session_snapshot") or {},
            stage_instruction=_stage_instruction(plan, step, final_stage),
        )
    except Exception as error:  # noqa: BLE001
        return _stage_failure(state, f"{type(error).__name__}: {error}", plan=plan)

    _record_run_usage(run, state)
    observations = [_observation(item) for item in run.tool_results]
    try:
        report = _parse_stage_report(run.answer, step.step_id)
    except Exception as error:  # noqa: BLE001
        report = PlanStageReport(
            step_id=step.step_id,
            status="blocked",
            summary=f"Stage report was invalid: {type(error).__name__}: {error}",
            next_step_suggestion="Retry this stage and return the required JSON report.",
        )

    return {
        "task_plan": plan,
        "pro_stage_report": report,
        "react_messages": run.messages,
        "react_session_snapshot": run.session_snapshot,
        "tool_observations": [*state.get("tool_observations", []), *observations],
        "route_history": [
            *state.get("route_history", []),
            f"pro_stage:{step.step_id}",
            *[f"langchain_{route}" for route in run.route_history],
        ],
    }


def advance_pro_task_plan(state: AgentState) -> dict[str, Any]:
    """Commit a stage report while keeping completed stages and artifacts immutable."""

    plan = state.get("task_plan")
    report = state.get("pro_stage_report")
    if not plan or not report:
        return _terminal_failure(state, "Pro stage produced no progress report.")

    steps = []
    for step in plan.steps:
        if step.step_id == report.step_id and step.status == "in_progress":
            step = step.model_copy(
                update={
                    "status": report.status,
                    "observation": report.summary,
                }
            )
        steps.append(step)
    facts = list(plan.facts)
    for fact in report.verified_facts:
        if fact and fact not in facts:
            facts.append(fact)
    artifacts = [*plan.artifacts, *report.artifacts]
    completed = report.status == "completed" and all(
        step.status == "completed" for step in steps
    )
    plan = plan.model_copy(
        update={
            "steps": steps,
            "facts": facts,
            "artifacts": artifacts[-24:],
            "iteration": plan.iteration + 1,
            "status": "completed" if completed else "active",
        }
    )
    if not completed and state.get("react_total_steps", 0) >= state[
        "config"
    ].react_total_max_steps:
        return _terminal_failure(
            state,
            "Pro plan exhausted its total stage execution budget.",
            plan=plan,
        )
    updates: dict[str, Any] = {
        "task_plan": plan,
        "route_history": [
            *state.get("route_history", []),
            f"pro_stage_{report.status}:{report.step_id}",
        ],
    }
    if completed:
        observations = state.get("tool_observations", [])
        citations = _source_citations(selected_source_tables(state), observations)
        trace = [
            AgentTraceStep(
                step=index,
                thought=step.description,
                action=step.action_type or "react_stage",
                observation=step.observation,
            )
            for index, step in enumerate(plan.steps, start=1)
        ]
        result = ComputeResult(
            value=report.summary or "All planned stages completed.",
            intermediate_steps=[step.description for step in plan.steps],
            cited_cells=citations,
            success=True,
            trace=trace,
        )
        updates.update(
            {
                "compute_result": result,
                "final_answer": FinalAnswer(
                    answer=str(result.value),
                    confidence=0.84,
                    citations=citations,
                ),
            }
        )
    return updates


def revise_pro_task_plan(state: AgentState) -> dict[str, Any]:
    """Insert one local repair stage; completed stages are never rewritten."""

    plan = state.get("task_plan")
    report = state.get("pro_stage_report")
    config = state["config"]
    revisions = state.get("pro_plan_revision_count", 0) + 1
    if not plan or not report or revisions > config.pro_plan_max_revisions:
        return _terminal_failure(state, "Pro plan exhausted its local revision budget.")

    blocked = next((s for s in plan.steps if s.step_id == report.step_id), None)
    if blocked is None:
        return _terminal_failure(state, "Blocked Pro stage is missing from the plan.")
    try:
        raw = _request_plan_revision(state, plan, report)
        repair = TaskPlanStep.model_validate(raw["repair_step"])
    except Exception:  # noqa: BLE001
        repair = TaskPlanStep(
            step_id=f"repair_{revisions}_{blocked.step_id}",
            description=(
                report.next_step_suggestion
                or f"Inspect the failure of stage {blocked.step_id} and repair it locally."
            ),
            action_type="local_repair",
            depends_on=list(blocked.depends_on),
            success_criteria=["The blocking observation is resolved with tool output."],
        )

    existing_ids = {step.step_id for step in plan.steps}
    if repair.step_id in existing_ids:
        repair = repair.model_copy(update={"step_id": f"repair_{revisions}_{blocked.step_id}"})
    steps: list[TaskPlanStep] = []
    for step in plan.steps:
        if step.step_id == blocked.step_id:
            step = step.model_copy(
                update={
                    "status": "pending",
                    "depends_on": list(dict.fromkeys([*step.depends_on, repair.step_id])),
                }
            )
            steps.append(repair)
        steps.append(step)
    updated = plan.model_copy(
        update={"steps": steps, "iteration": plan.iteration + 1, "status": "active"}
    )
    return {
        "task_plan": updated,
        "pro_stage_report": None,
        "pro_plan_revision_count": revisions,
        "route_history": [
            *state.get("route_history", []),
            f"pro_plan_local_revision:{repair.step_id}",
        ],
    }


def prepare_pro_plan_retry(state: AgentState) -> dict[str, Any]:
    """Turn output-review feedback into one extra plan stage."""

    verification = state.get("verification")
    review = state.get("artifact_review")
    feedback = (
        getattr(review, "reason", "")
        or getattr(verification, "reason", "")
        or "The previous output did not satisfy the delivery contract."
    )
    plan = state.get("task_plan") or _fallback_plan(
        state["input"].contextual_query(), state
    )
    retry_count = dict(state.get("retry_count", {}))
    retry_count["pro_output_repair"] = retry_count.get("pro_output_repair", 0) + 1
    suffix = plan.iteration + 1
    repair = TaskPlanStep(
        step_id=f"review_repair_{suffix}",
        description=f"Repair only the rejected output contract: {feedback}",
        action_type="review_repair",
        depends_on=[step.step_id for step in plan.steps if step.status == "completed"],
        success_criteria=[feedback],
    )
    plan = plan.model_copy(
        update={
            "steps": [*plan.steps, repair],
            "status": "active",
            "iteration": suffix,
        }
    )
    return {
        "task_plan": plan,
        "retry_count": retry_count,
        "pro_stage_report": None,
        "repair_feedback": feedback,
        "compute_result": None,
        "verification": None,
        "final_answer": None,
        "artifact_review": None,
        "route_history": [*state.get("route_history", []), "pro_review_repair_added"],
    }


def route_after_pro_plan_progress(state: AgentState) -> str:
    plan = state.get("task_plan")
    report = state.get("pro_stage_report")
    if not plan or plan.status in {"completed", "blocked"}:
        return "verify"
    if report and report.status == "blocked":
        return "revise"
    return "continue"


def route_after_pro_plan_revision(state: AgentState) -> str:
    """Do not re-enter execution after a terminal local-revision failure."""

    plan = state.get("task_plan")
    return "verify" if not plan or plan.status == "blocked" else "continue"


def _request_initial_plan(query: str, tables: list[Any], state: AgentState) -> dict[str, Any]:
    manifest = [
        {
            "table": f"table_{index}",
            "workbook": Path(table.workbook_id).name,
            "sheet": table.sheet_name,
            "range": table.cell_range,
            "rows": len(table.rows),
            "columns": table.columns,
            "parser_issues": table.metadata.get("parser_issues", []),
        }
        for index, table in enumerate(tables)
    ]
    route = state.get("task_route")
    prompt = f"""
Create a coarse execution plan for an Excel analysis agent. The plan is an outer
contract, not a list of tool calls. Each stage will be solved by its own local
ReAct loop, so describe observable outcomes and success criteria, not exact code.

Use one stage for a truly direct lookup and two to four stages for tasks that need
structural inspection, semantic derivation, calculation, comparison or charts.
Keep the user's goal unchanged. Include a final stage that produces grounded data
and any requested artifact. Return JSON only:
{{"result_contract":"...","steps":[{{"step_id":"s1","description":"...",
"action_type":"inspect|transform|analyze|deliver","depends_on":[],
"success_criteria":["observable condition"]}}]}}

User goal: {query}
Task route: {json.dumps(route.model_dump() if route else None, ensure_ascii=False)}
Selected source manifest: {json.dumps(manifest, ensure_ascii=False, default=str)}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "Write a compact hierarchical task plan. "
                    "Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        state["config"],
        model=state["config"].pro_plan_model,
        purpose="pro_outer_plan",
    )
    return _extract_json(content)


def _request_plan_revision(
    state: AgentState,
    plan: IterativeTaskPlan,
    report: PlanStageReport,
) -> dict[str, Any]:
    prompt = f"""
The current stage of a hierarchical Excel task plan is blocked. Add exactly one
small repair stage before retrying it. Do not rewrite completed stages and do not
change the user goal. The repair stage is itself executed by ReAct, so specify an
outcome rather than a tool sequence. Return JSON only:
{{"repair_step":{{"step_id":"repair_unique","description":"...",
"action_type":"local_repair","depends_on":[],"success_criteria":["..."]}}}}

Plan: {json.dumps(plan.model_dump(), ensure_ascii=False, default=str)}
Blocked report: {json.dumps(report.model_dump(), ensure_ascii=False, default=str)}
Recent tool observations: {json.dumps(
    [item.model_dump() for item in state.get('tool_observations', [])[-6:]],
    ensure_ascii=False,
    default=str,
)}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "Patch only the blocked part of a persistent plan. "
                    "Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        state["config"],
        model=state["config"].pro_plan_model,
        purpose="pro_local_replan",
    )
    return _extract_json(content)


def _validate_initial_plan(raw: dict[str, Any], goal: str, max_stages: int) -> IterativeTaskPlan:
    steps = [TaskPlanStep.model_validate(item) for item in raw.get("steps", [])]
    if not steps:
        raise ValueError("Planner returned no stages")
    steps = steps[:max_stages]
    ids = {step.step_id for step in steps}
    if len(ids) != len(steps):
        raise ValueError("Planner returned duplicate step ids")
    for step in steps:
        if any(dependency not in ids for dependency in step.depends_on):
            raise ValueError(f"Unknown dependency in stage {step.step_id}")
    return IterativeTaskPlan(
        goal=goal,
        result_contract=str(raw.get("result_contract") or "A grounded answer with evidence."),
        steps=steps,
    )


def _fallback_plan(goal: str, state: AgentState) -> IterativeTaskPlan:
    route = state.get("task_route")
    needs_chart = bool(route and route.needs_chart)
    steps = [
        TaskPlanStep(
            step_id="inspect_source",
            description=(
                "Understand the selected workbook structure and locate the fields "
                "and rows required by the user goal."
            ),
            action_type="inspect",
            success_criteria=[
                "Relevant source fields and row scope are verified from workbook tools."
            ],
        ),
        TaskPlanStep(
            step_id="solve_task",
            description=(
                "Compute or derive the requested result from the verified source "
                "while preserving row-level evidence."
            ),
            action_type="analyze",
            depends_on=["inspect_source"],
            success_criteria=["The requested result is produced and traceable to source rows."],
        ),
    ]
    if needs_chart:
        steps.append(
            TaskPlanStep(
                step_id="deliver_chart",
                description=(
                    "Create the requested chart from the verified final result and "
                    "check its labels and values."
                ),
                action_type="deliver",
                depends_on=["solve_task"],
                success_criteria=[
                    "A renderable chart artifact exists with correct axes and title."
                ],
            )
        )
    return IterativeTaskPlan(
        goal=goal,
        result_contract=(
            "Answer the user goal with traceable source evidence and requested artifacts."
        ),
        steps=steps,
    )


def _stage_instruction(plan: IterativeTaskPlan, step: TaskPlanStep, final_stage: bool) -> str:
    return f"""
You are executing one stage inside a persistent outer plan.

Overall goal: {plan.goal}
Result contract: {plan.result_contract}
Completed facts: {json.dumps(plan.facts, ensure_ascii=False)}
Current stage id: {step.step_id}
Current stage goal: {step.description}
Success criteria: {json.dumps(step.success_criteria, ensure_ascii=False)}
Is final stage: {str(final_stage).lower()}

Use your local ReAct loop freely to satisfy this stage. Inspect, calculate, repair
tool failures and add local substeps as needed, but do not abandon the overall
goal or redo completed stages. End with JSON only:
{{"step_id":"{step.step_id}","status":"completed|blocked","summary":"what was achieved",
"verified_facts":["tool-grounded fact"],
"artifacts":[{{"kind":"result|chart|evidence","description":"..."}}],
"next_step_suggestion":"only when blocked"}}
Mark completed only when every success criterion is supported by tool output.
""".strip()


def _parse_stage_report(text: str, expected_step_id: str) -> PlanStageReport:
    raw = _extract_json(text)
    raw["step_id"] = expected_step_id
    return PlanStageReport.model_validate(raw)


def _next_runnable_step(plan: IterativeTaskPlan) -> TaskPlanStep | None:
    completed = {step.step_id for step in plan.steps if step.status == "completed"}
    for step in plan.steps:
        if step.status == "in_progress":
            return step
    for step in plan.steps:
        if step.status == "pending" and set(step.depends_on).issubset(completed):
            return step
    return None


def _mark_in_progress(plan: IterativeTaskPlan, step_id: str) -> IterativeTaskPlan:
    return plan.model_copy(
        update={
            "steps": [
                step.model_copy(update={"status": "in_progress"})
                if step.step_id == step_id and step.status == "pending"
                else step
                for step in plan.steps
            ]
        }
    )


def _is_final_stage(plan: IterativeTaskPlan, step_id: str) -> bool:
    return all(
        step.step_id == step_id or step.status == "completed" for step in plan.steps
    )


def _record_run_usage(run: Any, state: AgentState) -> None:
    config = state["config"]
    for call in run.performance.get("llm", {}).get("calls", []):
        record_llm_call(
            purpose="pro_stage_react",
            provider=str(call.get("provider") or "dashscope"),
            model=str(call.get("model") or config.planner_model),
            elapsed_ms=int(call.get("elapsed_ms") or 0),
            prompt_tokens=int(call.get("prompt_tokens") or 0),
            completion_tokens=int(call.get("completion_tokens") or 0),
            total_tokens=int(call.get("total_tokens") or 0),
            cached_tokens=int(call.get("cached_tokens") or 0),
            success=bool(call.get("success", True)),
        )


def _stage_failure(
    state: AgentState,
    message: str,
    *,
    plan: IterativeTaskPlan | None = None,
) -> dict[str, Any]:
    current = _next_runnable_step(plan) if plan else None
    report = PlanStageReport(
        step_id=current.step_id if current else "unknown",
        status="blocked",
        summary=message,
        next_step_suggestion="Inspect the failure and retry the current stage locally.",
    )
    return {
        "task_plan": plan or state.get("task_plan"),
        "pro_stage_report": report,
        "errors": [
            *state.get("errors", []),
            AgentError(node="run_pro_plan_stage", message=message),
        ],
        "route_history": [*state.get("route_history", []), "pro_stage_failed"],
    }


def _terminal_failure(
    state: AgentState,
    message: str,
    *,
    plan: IterativeTaskPlan | None = None,
) -> dict[str, Any]:
    plan = plan or state.get("task_plan")
    if plan:
        plan = plan.model_copy(update={"status": "blocked"})
    return {
        "task_plan": plan,
        "compute_result": ComputeResult(success=False, error=message),
        "errors": [*state.get("errors", []), AgentError(node="pro_task_plan", message=message)],
        "route_history": [*state.get("route_history", []), "pro_plan_blocked"],
    }
