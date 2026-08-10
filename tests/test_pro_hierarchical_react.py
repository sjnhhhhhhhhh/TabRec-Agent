from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain.messages import HumanMessage

from tabrec_agent.nodes import hierarchical_react
from tabrec_agent.graph import (
    route_after_langchain_review,
    route_after_langchain_verification,
)
from tabrec_agent.nodes.hierarchical_react import (
    advance_pro_task_plan,
    create_pro_task_plan,
    mark_pro_stage_run,
    prepare_pro_plan_retry,
    revise_pro_task_plan,
    route_after_pro_planning,
    route_after_pro_stage_budget,
    route_after_pro_plan_progress,
    route_after_pro_plan_revision,
    run_pro_plan_stage,
)
from tabrec_agent.schemas import (
    ArtifactReview,
    FinalAnswer,
    InputPayload,
    IterativeTaskPlan,
    MainAgentConfig,
    PlanStageReport,
    TableIR,
    TaskPlanStep,
    TaskRoute,
    ToolObservation,
    VerificationResult,
)


def _table() -> TableIR:
    return TableIR(
        table_id="wb::sheet::A1:B3",
        workbook_id="/tmp/wb.xlsx",
        sheet_id="wb::sheet",
        sheet_name="sheet",
        cell_range="A1:B3",
        columns=["城市", "投资"],
        rows=[{"城市": "上海", "投资": 120}, {"城市": "北京", "投资": 90}],
        metadata={"data_start_row": 2},
    )


def _state(**overrides):
    state = {
        "input": InputPayload(
            user_query="比较城市投资并画图",
            oracle_workbook_paths=["/tmp/wb.xlsx"],
        ),
        "config": MainAgentConfig(react_engine="langchain"),
        "retrieved_tables": [_table()],
        "task_route": TaskRoute(
            operation="visualize",
            needs_chart=True,
            needs_calculation=True,
        ),
        "route_history": [],
        "errors": [],
        "tool_observations": [],
    }
    state.update(overrides)
    return state


def _plan() -> IterativeTaskPlan:
    return IterativeTaskPlan(
        goal="比较城市投资并画图",
        result_contract="给出比较结果、证据和柱状图",
        steps=[
            TaskPlanStep(
                step_id="inspect",
                description="确认城市和投资字段",
                action_type="inspect",
                success_criteria=["字段和范围由工具确认"],
            ),
            TaskPlanStep(
                step_id="deliver",
                description="计算比较并生成图表",
                action_type="deliver",
                depends_on=["inspect"],
                success_criteria=["结果与图表均有证据"],
            ),
        ],
    )


def test_outer_plan_is_coarse_and_persisted(monkeypatch):
    monkeypatch.setattr(hierarchical_react, "planner_available", lambda _: True)
    monkeypatch.setattr(
        hierarchical_react,
        "_request_initial_plan",
        lambda *args: {
            "execution_mode": "planned",
            "result_contract": "答案和图表可溯源",
            "steps": [
                {
                    "step_id": "inspect",
                    "description": "确认数据结构和分析范围",
                    "action_type": "inspect",
                    "success_criteria": ["字段和范围已确认"],
                },
                {
                    "step_id": "deliver",
                    "description": "完成计算并交付图表",
                    "action_type": "deliver",
                    "depends_on": ["inspect"],
                    "success_criteria": ["图表和证据存在"],
                },
            ],
        },
    )

    update = create_pro_task_plan(_state())

    assert [step.step_id for step in update["task_plan"].steps] == ["inspect", "deliver"]
    assert update["task_plan"].steps[0].tool_name is None
    assert update["route_history"][-1] == "pro_plan_created"


def test_direct_lookup_skips_outer_plan(monkeypatch):
    monkeypatch.setattr(hierarchical_react, "planner_available", lambda _: True)
    monkeypatch.setattr(
        hierarchical_react,
        "_request_initial_plan",
        lambda *args: {
            "execution_mode": "direct",
            "reason": "One grounded lookup does not benefit from milestones.",
            "result_contract": "Return one teacher name with row evidence.",
            "steps": [],
        },
    )

    update = create_pro_task_plan(
        _state(
            input=InputPayload(
                user_query="x年级x班1的班主任是谁",
                oracle_workbook_paths=["/tmp/wb.xlsx"],
            ),
            task_route=TaskRoute(operation="lookup"),
        )
    )

    assert update["pro_execution_mode"] == "direct"
    assert update["task_plan"] is None
    assert route_after_pro_planning({**_state(), **update}) == "direct"
    assert update["route_history"][-1] == "pro_direct_execution"


def test_each_stage_gets_its_own_local_react_contract(monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            answer=(
                '{"step_id":"inspect","status":"completed",'
                '"summary":"字段已确认","verified_facts":["投资列为数值"],'
                '"artifacts":[],"next_step_suggestion":""}'
            ),
            messages=[HumanMessage(content="stage")],
            session_snapshot={"latest_result_rows": []},
            tool_results=[
                {
                    "tool_name": "inspect_table",
                    "data": {"success": True, "rows": [{"城市": "上海", "投资": 120}]},
                }
            ],
            route_history=["tool:inspect_table", "final"],
            performance={"llm": {"calls": []}},
        )

    monkeypatch.setattr(hierarchical_react, "run_langchain_agent_on_tables", fake_run)
    update = run_pro_plan_stage(_state(task_plan=_plan()))

    assert "Current stage id: inspect" in captured["stage_instruction"]
    assert "Current stage goal: 确认城市和投资字段" in captured["stage_instruction"]
    assert update["pro_stage_report"].status == "completed"
    assert update["task_plan"].steps[0].status == "in_progress"
    assert update["tool_observations"][0].tool_name == "inspect_table"


def test_stage_progress_preserves_completed_work_and_advances():
    plan = _plan().model_copy(
        update={
            "steps": [
                _plan().steps[0].model_copy(update={"status": "in_progress"}),
                _plan().steps[1],
            ]
        }
    )
    report = PlanStageReport(
        step_id="inspect",
        status="completed",
        summary="字段已确认",
        verified_facts=["投资列为数值"],
    )
    update = advance_pro_task_plan(_state(task_plan=plan, pro_stage_report=report))

    assert update["task_plan"].steps[0].status == "completed"
    assert update["task_plan"].steps[1].status == "pending"
    assert update["task_plan"].facts == ["投资列为数值"]
    routed_state = {**_state(), **update, "pro_stage_report": report}
    assert route_after_pro_plan_progress(routed_state) == "continue"


def test_local_replan_revises_blocked_stage_without_growing_plan(monkeypatch):
    plan = _plan().model_copy(
        update={
            "steps": [
                _plan().steps[0].model_copy(update={"status": "completed"}),
                _plan().steps[1].model_copy(update={"status": "blocked"}),
            ]
        }
    )
    report = PlanStageReport(
        step_id="deliver",
        status="blocked",
        summary="图表缺少可用结果行",
        next_step_suggestion="先生成图表所需的聚合结果",
    )
    monkeypatch.setattr(
        hierarchical_react,
        "_request_plan_revision",
        lambda *args: {
            "revised_stage": {
                "step_id": "deliver",
                "description": "重新生成可渲染的聚合结果并完成图表",
                "action_type": "deliver",
                "depends_on": ["inspect"],
                "success_criteria": ["得到数值型 x/y 结果"],
            }
        },
    )

    update = revise_pro_task_plan(_state(task_plan=plan, pro_stage_report=report))
    steps = update["task_plan"].steps

    assert len(steps) == 2
    assert steps[0].step_id == "inspect" and steps[0].status == "completed"
    assert steps[1].step_id == "deliver" and steps[1].status == "pending"
    assert steps[1].description == "重新生成可渲染的聚合结果并完成图表"
    assert update["repair_feedback"] == "图表缺少可用结果行"


def test_exhausted_revision_budget_routes_to_verification_instead_of_looping():
    plan = _plan().model_copy(
        update={
            "steps": [
                _plan().steps[0].model_copy(update={"status": "completed"}),
                _plan().steps[1].model_copy(update={"status": "blocked"}),
            ]
        }
    )
    report = PlanStageReport(
        step_id="deliver",
        status="blocked",
        summary="still blocked",
    )
    state = _state(
        task_plan=plan,
        pro_stage_report=report,
        pro_plan_revision_count=MainAgentConfig().pro_plan_max_revisions,
    )

    update = revise_pro_task_plan(state)

    assert update["task_plan"].status == "blocked"
    assert route_after_pro_plan_revision({**state, **update}) == "verify"


def test_pro_stage_budget_blocks_before_starting_another_inner_react():
    config = MainAgentConfig(pro_max_stage_runs=2)
    state = _state(config=config, task_plan=_plan(), pro_stage_runs=2)

    update = mark_pro_stage_run(state)

    assert update["task_plan"].status == "blocked"
    assert update["compute_result"].success is False
    assert route_after_pro_stage_budget({**state, **update}) == "verify"


def test_completed_final_stage_uses_answer_instead_of_progress_summary():
    plan = _plan().model_copy(
        update={
            "steps": [
                _plan().steps[0].model_copy(update={"status": "completed"}),
                _plan().steps[1].model_copy(update={"status": "in_progress"}),
            ]
        }
    )
    report = PlanStageReport(
        step_id="deliver",
        status="completed",
        summary="已完成比较和图表校验",
        answer="上海投资为 120，北京投资为 90，上海高 30。",
    )

    update = advance_pro_task_plan(_state(task_plan=plan, pro_stage_report=report))

    assert update["compute_result"].value == report.answer
    assert update["final_answer"].answer == report.answer


def test_cyclic_plan_is_rejected_before_execution():
    raw = {
        "execution_mode": "planned",
        "steps": [
            {"step_id": "s1", "description": "第一步", "depends_on": ["s2"]},
            {"step_id": "s2", "description": "第二步", "depends_on": ["s1"]},
        ],
    }

    with pytest.raises(ValueError, match="cyclic"):
        hierarchical_react._validate_planning_decision(raw, "目标", 4)


def test_final_stage_report_requires_answer_draft():
    raw = '{"step_id":"deliver","status":"completed","summary":"已完成"}'

    with pytest.raises(ValueError, match="answer draft"):
        hierarchical_react._parse_stage_report(raw, "deliver", final_stage=True)


def test_terminal_blocked_plan_does_not_enter_output_retry():
    plan = _plan().model_copy(update={"status": "blocked"})
    state = _state(
        task_plan=plan,
        pro_execution_mode="planned",
        verification=VerificationResult(
            passed=False,
            reason="阶段预算耗尽",
            retry_target="react_loop",
        ),
        artifact_review=ArtifactReview(
            passed=False,
            reason="无可交付答案",
            repair_target="chart",
        ),
    )

    # Must not retry: the plan is terminally blocked. And with no answer to hand
    # onward it goes to synthesize, because answer_agent only rewrites an existing
    # draft and would leave the run ending with no final_answer at all.
    assert route_after_langchain_verification(state) == "give_up"
    assert route_after_langchain_review(state) == "finish"


def test_a_blocked_plan_that_still_produced_an_answer_is_reviewed():
    """Giving up is about having nothing to say, not about the plan's status."""
    plan = _plan().model_copy(update={"status": "blocked"})
    state = _state(
        task_plan=plan,
        pro_execution_mode="planned",
        final_answer=FinalAnswer(answer="华东营收最高。", confidence=0.5),
        verification=VerificationResult(
            passed=False,
            reason="阶段预算耗尽",
            retry_target="react_loop",
        ),
    )

    assert route_after_langchain_verification(state) == "review"


def test_review_failure_reopens_final_stage_without_growing_plan():
    plan = _plan().model_copy(
        update={
            "steps": [step.model_copy(update={"status": "completed"}) for step in _plan().steps],
            "status": "completed",
        }
    )
    update = prepare_pro_plan_retry(
        _state(
            task_plan=plan,
            artifact_review=ArtifactReview(
                passed=False,
                reason="图表横轴标签错误",
                repair_target="chart",
            ),
        )
    )

    assert update["task_plan"].status == "active"
    assert len(update["task_plan"].steps) == 2
    assert all(step.status == "completed" for step in update["task_plan"].steps[:-1])
    assert update["task_plan"].steps[-1].status == "pending"
    assert "图表横轴标签错误" in update["task_plan"].steps[-1].success_criteria


def test_retry_reopens_blocked_middle_stage_and_keeps_dependencies_runnable():
    base = _plan()
    final = TaskPlanStep(
        step_id="final",
        description="交付答案",
        depends_on=["deliver"],
    )
    plan = base.model_copy(
        update={
            "steps": [
                base.steps[0].model_copy(update={"status": "completed"}),
                base.steps[1].model_copy(update={"status": "blocked"}),
                final,
            ],
            "status": "blocked",
        }
    )

    update = prepare_pro_plan_retry(_state(task_plan=plan))

    assert update["task_plan"].steps[1].status == "pending"
    assert update["task_plan"].steps[2].status == "pending"
    assert hierarchical_react._next_runnable_step(update["task_plan"]).step_id == "deliver"
