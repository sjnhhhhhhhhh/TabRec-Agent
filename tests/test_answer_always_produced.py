"""A run must never end without an answer, and serving must never need one to exist.

The reported symptom was the frontend showing `接口暂不可用：'final_answer'`: the Pro
graph reached END with no final_answer, and the backend indexed the key directly.
"""

import backend
from tabrec_agent.graph import (
    route_after_langchain_verification,
    route_after_pro_plan_progress,
)
from tabrec_agent.nodes.synthesize import synthesize
from tabrec_agent.schemas import (
    ComputeResult,
    FinalAnswer,
    InputPayload,
    IterativeTaskPlan,
    MainAgentConfig,
    RetrievalHit,
    TableIR,
    TaskPlanStep,
    VerificationResult,
)


def _table() -> TableIR:
    return TableIR(
        table_id="t1",
        workbook_id="/data/2023年销售明细.xlsx",
        sheet_id="sheet1",
        sheet_name="华东区",
        cell_range="A1:D9",
        columns=["区域", "月份", "营收"],
        rows=[{"区域": "华东", "月份": "1月", "营收": 100}],
    )


def _blocked_plan() -> IterativeTaskPlan:
    return IterativeTaskPlan(
        goal="统计各区域营收",
        status="blocked",
        steps=[
            TaskPlanStep(
                step_id="s1",
                description="定位营收字段",
                status="completed",
                observation="已确认 C 列为营收",
            ),
            TaskPlanStep(
                step_id="s2",
                description="按区域汇总营收",
                status="blocked",
                observation="表中没有可用于分组的区域维度",
            ),
        ],
    )


def _failed_state() -> dict:
    return {
        "input": InputPayload(index_name="real", user_query="各区域营收是多少"),
        "config": MainAgentConfig(react_engine="langchain"),
        "retrieval_hits": [RetrievalHit(table_id="t1", score=0.4, reason="hit")],
        "retrieved_tables": [_table()],
        "task_plan": _blocked_plan(),
        "compute_result": ComputeResult(
            success=False, error="Pro plan exhausted its local revision budget."
        ),
        "verification": VerificationResult(
            passed=False, reason="ReAct produced no result", retry_target="react_loop"
        ),
        "pro_execution_mode": "planned",
    }


def test_a_run_with_nothing_to_say_routes_to_synthesize():
    assert route_after_langchain_verification(_failed_state()) == "give_up"


def test_a_passing_run_still_goes_to_the_answer_writer():
    state = _failed_state()
    state["verification"] = VerificationResult(passed=True, reason="ok")
    state["final_answer"] = FinalAnswer(answer="华东 100 万元。", confidence=0.8)

    assert route_after_langchain_verification(state) == "review"


def test_synthesize_never_claims_success_for_a_failed_run():
    """_deterministic_answer's fallback is "已完成分析。" — a lie for a failed run."""
    update = synthesize(_failed_state())

    answer = update["final_answer"].answer
    assert update["final_answer"].confidence == 0.0
    assert "已完成分析" not in answer
    assert "没能" in answer


def test_the_failure_answer_names_the_tables_so_bad_retrieval_is_diagnosable():
    answer = synthesize(_failed_state())["final_answer"].answer

    # The dominant cause is retrieval landing on the wrong sheet, and only the
    # user can tell. Naming what we actually read is what makes that visible.
    assert "2023年销售明细.xlsx" in answer
    assert "华东区" in answer
    assert "工作表" in answer


def test_the_failure_answer_reports_where_it_got_stuck():
    answer = synthesize(_failed_state())["final_answer"].answer

    assert "已确认 C 列为营收" in answer
    assert "表中没有可用于分组的区域维度" in answer


def test_the_failure_reason_is_carried_as_a_warning():
    warnings = synthesize(_failed_state())["final_answer"].warnings

    assert any("revision budget" in warning for warning in warnings)


def test_serving_a_state_with_no_answer_does_not_raise():
    """Belt and braces: the serving layer must not depend on a state key existing."""
    state = _failed_state()
    assert "final_answer" not in state

    response = backend._state_to_response(state, {"total_elapsed_ms": 1})

    assert response["answer"]
    assert response["result"]["success"] is False


def test_pro_progress_router_sends_a_blocked_plan_onward_rather_than_looping():
    state = _failed_state()
    assert route_after_pro_plan_progress(state) == "verify"
