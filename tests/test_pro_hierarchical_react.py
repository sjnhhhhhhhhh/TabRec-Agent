from __future__ import annotations

from types import SimpleNamespace

from langchain.messages import HumanMessage

from tabrec_agent.nodes import hierarchical_react
from tabrec_agent.nodes.hierarchical_react import (
    advance_pro_task_plan,
    create_pro_task_plan,
    prepare_pro_plan_retry,
    revise_pro_task_plan,
    route_after_pro_plan_progress,
    route_after_pro_plan_revision,
    run_pro_plan_stage,
)
from tabrec_agent.schemas import (
    ArtifactReview,
    InputPayload,
    IterativeTaskPlan,
    MainAgentConfig,
    PlanStageReport,
    TableIR,
    TaskPlanStep,
    TaskRoute,
    ToolObservation,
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


def test_local_replan_inserts_repair_without_rewriting_completed_step(monkeypatch):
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
            "repair_step": {
                "step_id": "repair_chart_data",
                "description": "生成可渲染的聚合结果",
                "action_type": "local_repair",
                "depends_on": ["inspect"],
                "success_criteria": ["得到数值型 x/y 结果"],
            }
        },
    )

    update = revise_pro_task_plan(_state(task_plan=plan, pro_stage_report=report))
    steps = {step.step_id: step for step in update["task_plan"].steps}

    assert steps["inspect"].status == "completed"
    assert steps["repair_chart_data"].status == "pending"
    assert steps["deliver"].status == "pending"
    assert "repair_chart_data" in steps["deliver"].depends_on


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


def test_total_stage_budget_blocks_plan_before_graph_recursion_limit():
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
        status="blocked",
        summary="no progress",
    )
    config = MainAgentConfig(react_total_max_steps=2)

    update = advance_pro_task_plan(
        _state(
            config=config,
            task_plan=plan,
            pro_stage_report=report,
            react_total_steps=2,
        )
    )

    assert update["task_plan"].status == "blocked"
    assert update["compute_result"].success is False
    assert route_after_pro_plan_progress({**_state(), **update}) == "verify"


def test_review_failure_adds_one_repair_stage():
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
    assert all(step.status == "completed" for step in update["task_plan"].steps[:-1])
    assert update["task_plan"].steps[-1].action_type == "review_repair"
    assert "图表横轴标签错误" in update["task_plan"].steps[-1].description
