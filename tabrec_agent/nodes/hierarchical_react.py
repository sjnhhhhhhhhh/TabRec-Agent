from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tabrec_agent.deadline import DeadlineExceeded, has_budget_for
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
    """Choose direct ReAct or create a coarse plan after source reconnaissance."""

    existing = state.get("task_plan")
    if existing and existing.status == "active":
        return {
            "pro_execution_mode": "planned",
            "route_history": [*state.get("route_history", []), "pro_plan_reused"],
        }

    tables = selected_source_tables(state)
    query = state["input"].contextual_query()
    config = state["config"]
    plan: IterativeTaskPlan | None
    execution_mode = "planned"
    error_message = ""
    if not config.pro_hierarchical_plan_enabled:
        plan = _fallback_plan(query, state)
    else:
        try:
            if not planner_available(config):
                raise RuntimeError("hierarchical planner unavailable")
            raw = _request_initial_plan(query, tables, state)
            execution_mode, plan = _validate_planning_decision(
                raw,
                query,
                min(config.pro_plan_max_stages, 4),
            )
        except Exception as error:  # noqa: BLE001
            error_message = f"{type(error).__name__}: {error}"
            plan = _fallback_plan(query, state)

    updates: dict[str, Any] = {
        "task_plan": plan,
        "pro_execution_mode": execution_mode,
        "pro_plan_revision_count": 0,
        "pro_stage_runs": 0,
        "pro_stage_report": None,
        "route_history": [
            *state.get("route_history", []),
            (
                "pro_direct_execution"
                if execution_mode == "direct"
                else "pro_plan_created"
            )
            if not error_message
            else "pro_plan_fallback",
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

    # A stage needs at least one full model round trip. Starting one we cannot
    # finish costs a paid call and still ends in a cut-off answer, so stop here
    # and let the completed stages' facts carry the answer instead. This is a
    # terminal failure rather than a stage failure on purpose: revising the plan
    # would spend more budget we have already established does not exist.
    if not has_budget_for(float(state["config"].planner_timeout_seconds)):
        return _terminal_failure(
            state,
            "Pro plan stopped early: the request wall-clock budget ran out.",
            plan=plan,
        )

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
    except DeadlineExceeded as error:
        return _terminal_failure(state, f"Pro plan ran out of time: {error}", plan=plan)
    except Exception as error:  # noqa: BLE001
        return _stage_failure(state, f"{type(error).__name__}: {error}", plan=plan)

    _record_run_usage(run, state)
    observations = [_observation(item) for item in run.tool_results]
    try:
        report = _parse_stage_report(run.answer, step.step_id, final_stage=final_stage)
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
            value=report.answer,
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
    """Revise only the blocked milestone without growing the outer plan."""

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
        revision = TaskPlanStep.model_validate(raw["revised_stage"])
    except Exception:  # noqa: BLE001
        revision = blocked.model_copy(
            update={
                "status": "pending",
                "observation": "",
                "success_criteria": list(
                    dict.fromkeys(
                        [
                            *blocked.success_criteria,
                            report.next_step_suggestion
                            or "使用表格工具解决当前阻塞问题，并产出可验证结果。",
                        ]
                    )
                ),
            }
        )
    else:
        revision = revision.model_copy(
            update={
                "step_id": blocked.step_id,
                "status": "pending",
                "observation": "",
                "depends_on": list(blocked.depends_on),
            }
        )

    steps = [revision if step.step_id == blocked.step_id else step for step in plan.steps]
    updated = plan.model_copy(
        update={"steps": steps, "iteration": plan.iteration + 1, "status": "active"}
    )
    return {
        "task_plan": updated,
        "pro_stage_report": None,
        "pro_plan_revision_count": revisions,
        "repair_feedback": report.summary,
        "route_history": [
            *state.get("route_history", []),
            f"pro_plan_stage_revised:{blocked.step_id}",
        ],
    }


def prepare_pro_plan_retry(state: AgentState) -> dict[str, Any]:
    """Reopen the final milestone with review feedback instead of growing the plan."""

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
    reopened_steps = []
    for index, step in enumerate(plan.steps):
        updates: dict[str, Any] = {}
        if step.status == "blocked":
            updates.update({"status": "pending", "observation": ""})
        if index == len(plan.steps) - 1:
            updates.update(
                {
                    "status": "pending",
                    "observation": "",
                    "success_criteria": list(
                        dict.fromkeys([*step.success_criteria, feedback])
                    ),
                }
            )
        reopened_steps.append(step.model_copy(update=updates) if updates else step)
    plan = plan.model_copy(
        update={
            "steps": reopened_steps,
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
        "route_history": [*state.get("route_history", []), "pro_final_stage_reopened"],
    }


def route_after_pro_planning(state: AgentState) -> str:
    return "direct" if state.get("pro_execution_mode") == "direct" else "planned"


def mark_pro_stage_run(state: AgentState) -> dict[str, Any]:
    """Reserve one complete inner ReAct run before paying for its execution."""

    stage_runs = state.get("pro_stage_runs", 0)
    if stage_runs >= state["config"].pro_max_stage_runs:
        return _terminal_failure(
            state,
            "Pro plan exhausted its stage execution budget before the next run.",
        )
    stage_runs += 1
    return {
        "pro_stage_runs": stage_runs,
        "route_history": [
            *state.get("route_history", []),
            f"pro_stage_run_{stage_runs}",
        ],
    }


def route_after_pro_stage_budget(state: AgentState) -> str:
    plan = state.get("task_plan")
    return "verify" if not plan or plan.status == "blocked" else "run"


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
    selected_ids = {table.table_id for table in tables}
    reconnaissance = [
        {
            "table_id": inspection.table_id,
            "summary": inspection.summary,
            "time_range": inspection.time_range,
            "unit_notes": inspection.unit_notes,
            "matched_terms": inspection.matched_terms,
            "matched_rows": inspection.matched_rows[:3],
            "sample_rows": inspection.sample_rows[:3],
            "parser_issues": inspection.parser_issues,
        }
        for inspection in state.get("candidate_inspections", [])
        if inspection.table_id in selected_ids
    ]
    prompt = f"""
Decide whether this Excel task needs an outer plan after source reconnaissance.
A direct lookup, one filter, one aggregation, or one chart from already identified
columns should use execution_mode "direct" and no steps. Use "planned" only when
the task has multiple genuinely distinct business outcomes, such as resolving an
ambiguous structure before analysis, deriving a semantic dimension before an
aggregation, joining sheets, or producing several dependent deliverables.

For planned work, create two to four coarse milestones. A milestone describes an
observable business outcome and may contain many tool calls in its local ReAct
loop. Do not create separate milestones for locating a row, extracting a value,
validating a value, formatting prose, or returning the answer. Do not prescribe
tools or code. The final milestone should include any requested artifact and its
validation rather than adding a separate "answer user" stage. Write every
user-visible natural-language field in concise Simplified Chinese, including
reason, result_contract, description, and success_criteria. Keep step_id and
action_type as machine-readable English identifiers. Return JSON only:
{{"execution_mode":"direct|planned","reason":"...","result_contract":"...",
"steps":[{{"step_id":"s1","description":"...",
"action_type":"inspect|transform|analyze|deliver","depends_on":[],
"success_criteria":["observable condition"]}}]}}

User goal: {query}
Task route: {json.dumps(route.model_dump() if route else None, ensure_ascii=False)}
Selected source manifest: {json.dumps(manifest, ensure_ascii=False, default=str)}
Source reconnaissance: {json.dumps(reconnaissance, ensure_ascii=False, default=str)}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "Choose direct execution unless coarse planning adds real value. "
                    "When needed, write only stable business milestones. "
                    "All user-visible plan text must be concise Simplified Chinese. "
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
The current milestone of a hierarchical Excel task plan is blocked. Revise only
that milestone so its local ReAct loop can try a different strategy. Do not add a
new milestone, rewrite completed milestones, change dependencies, prescribe tool
calls, or change the user goal. Keep the same step_id. Write description and
success_criteria in concise Simplified Chinese. Return JSON only:
{{"revised_stage":{{"step_id":"same_id","description":"...",
"action_type":"inspect|transform|analyze|deliver","depends_on":[],
"success_criteria":["observable outcome"]}}}}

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
                    "Revise only the blocked milestone without growing the plan. "
                    "Write all user-visible plan text in Simplified Chinese. "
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


def _validate_planning_decision(
    raw: dict[str, Any],
    goal: str,
    max_stages: int,
) -> tuple[str, IterativeTaskPlan | None]:
    execution_mode = str(raw.get("execution_mode") or "planned").strip().lower()
    if execution_mode == "direct":
        return "direct", None
    if execution_mode != "planned":
        raise ValueError(f"Unknown Pro execution mode: {execution_mode}")
    steps = [TaskPlanStep.model_validate(item) for item in raw.get("steps", [])]
    if not steps:
        raise ValueError("Planner returned no stages")
    steps = steps[:max_stages]
    if len(steps) == 1:
        return "direct", None
    ids = {step.step_id for step in steps}
    if len(ids) != len(steps):
        raise ValueError("Planner returned duplicate step ids")
    for step in steps:
        if any(dependency not in ids for dependency in step.depends_on):
            raise ValueError(f"Unknown dependency in stage {step.step_id}")
    _validate_acyclic_dependencies(steps)
    return (
        "planned",
        IterativeTaskPlan(
            goal=goal,
            result_contract=str(
                raw.get("result_contract") or "A grounded answer with evidence."
            ),
            steps=steps,
        ),
    )


def _fallback_plan(goal: str, state: AgentState) -> IterativeTaskPlan:
    route = state.get("task_route")
    needs_chart = bool(route and route.needs_chart)
    steps = [
        TaskPlanStep(
            step_id="inspect_source",
            description="理解候选工作簿结构，定位完成用户目标所需的字段和数据范围。",
            action_type="inspect",
            success_criteria=["已通过表格工具确认相关字段和数据范围。"],
        ),
        TaskPlanStep(
            step_id="solve_task",
            description="基于已确认的数据完成计算或推导，并保留原始行级证据。",
            action_type="analyze",
            depends_on=["inspect_source"],
            success_criteria=["已得到用户所需结果，且结果可追溯到原始数据行。"],
        ),
    ]
    if needs_chart:
        steps.append(
            TaskPlanStep(
                step_id="deliver_chart",
                description="基于最终结果生成用户要求的图表，并核对标签与数值。",
                action_type="deliver",
                depends_on=["solve_task"],
                success_criteria=["已生成可展示且坐标轴、标题和数值正确的图表。"],
            )
        )
    return IterativeTaskPlan(
        goal=goal,
        result_contract="回答用户问题，提供可追溯的原始证据及所需产物。",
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
"next_step_suggestion":"only when blocked","answer":"final user-facing draft"}}
Mark completed only when every success criterion is supported by tool output.
When Is final stage is true and status is completed, answer is mandatory and
must directly answer the overall user goal with all material values and units.
For non-final stages, leave answer empty.
Write all natural-language values in the JSON report in concise Simplified Chinese.
""".strip()


def _parse_stage_report(
    text: str,
    expected_step_id: str,
    *,
    final_stage: bool = False,
) -> PlanStageReport:
    raw = _extract_json(text)
    raw["step_id"] = expected_step_id
    report = PlanStageReport.model_validate(raw)
    if final_stage and report.status == "completed" and not report.answer.strip():
        raise ValueError("The final Pro stage did not return its required answer draft")
    return report


def _validate_acyclic_dependencies(steps: list[TaskPlanStep]) -> None:
    """Reject cyclic plans before they enter the execution graph."""

    dependencies = {step.step_id: set(step.depends_on) for step in steps}
    ready = [step.step_id for step in steps if not dependencies[step.step_id]]
    visited = 0
    while ready:
        completed = ready.pop()
        visited += 1
        for step_id, pending in dependencies.items():
            if completed in pending:
                pending.remove(completed)
                if not pending:
                    ready.append(step_id)
    if visited != len(steps):
        cyclic = sorted(step_id for step_id, pending in dependencies.items() if pending)
        raise ValueError(f"Planner returned cyclic stage dependencies: {cyclic}")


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
    if current is None and plan:
        current = next(
            (
                step
                for step in plan.steps
                if step.status in {"in_progress", "blocked"}
            ),
            None,
        )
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
