import time

import pytest

from tabrec_agent.deadline import (
    DeadlineExceeded,
    bounded_timeout,
    deadline_exceeded,
    has_budget_for,
    remaining_seconds,
    request_deadline,
)
from tabrec_agent.runtime import _degrade_to_partial_answer
from tabrec_agent.schemas import (
    ComputeResult,
    FinalAnswer,
    IterativeTaskPlan,
    TaskPlanStep,
)


def test_no_budget_leaves_per_call_timeouts_untouched():
    """Benchmarks and offline batches run with the budget disabled."""
    assert remaining_seconds() is None
    assert bounded_timeout(35.0) == 35.0
    assert deadline_exceeded() is False
    assert has_budget_for(9999.0) is True


def test_per_call_timeout_shrinks_to_what_the_request_has_left():
    with request_deadline(10.0):
        assert bounded_timeout(35.0) == pytest.approx(10.0, abs=0.2)


def test_per_call_timeout_is_not_inflated_past_its_own_ceiling():
    with request_deadline(600.0):
        assert bounded_timeout(35.0) == 35.0


def test_exhausted_budget_fails_fast_instead_of_passing_a_useless_timeout():
    with request_deadline(0.0):
        with pytest.raises(DeadlineExceeded):
            bounded_timeout(35.0)


def test_budget_is_scoped_to_the_context_and_restored_on_exit():
    with request_deadline(30.0):
        assert remaining_seconds() is not None
    assert remaining_seconds() is None


def test_has_budget_for_rejects_work_that_cannot_finish():
    with request_deadline(3.0):
        assert has_budget_for(1.0) is True
        assert has_budget_for(35.0) is False


def test_degrade_salvages_plan_facts_when_no_answer_exists_yet():
    plan = IterativeTaskPlan(
        goal="统计各区域营收",
        facts=["华东 2023 全年营收 1.2 亿元"],
        steps=[
            TaskPlanStep(
                step_id="s1",
                description="定位营收字段",
                status="completed",
                observation="已确认 D 列为营收",
            ),
            TaskPlanStep(step_id="s2", description="按区域汇总", status="in_progress"),
        ],
    )
    state = {"task_plan": plan}

    _degrade_to_partial_answer(state)

    answer = state["final_answer"].answer
    assert "华东 2023 全年营收 1.2 亿元" in answer
    assert "已确认 D 列为营收" in answer
    # An in-progress stage has established nothing worth reporting.
    assert "按区域汇总" not in answer
    assert "不完整" in answer
    assert state["final_answer"].confidence == 0.3
    assert state["compute_result"].success is False


def test_degrade_labels_an_answer_that_already_existed_without_discarding_it():
    state = {
        "final_answer": FinalAnswer(answer="华东营收最高。", confidence=0.9),
        "compute_result": ComputeResult(value="华东", success=True),
    }

    _degrade_to_partial_answer(state)

    assert "华东营收最高。" in state["final_answer"].answer
    assert "不完整" in state["final_answer"].answer
    # A cut-off run must not keep advertising high confidence.
    assert state["final_answer"].confidence == 0.4
    # The successful compute result is left alone; only the answer is relabelled.
    assert state["compute_result"].success is True


def test_degrade_is_honest_when_nothing_was_established():
    state: dict = {}

    _degrade_to_partial_answer(state)

    assert state["final_answer"].confidence == 0.0
    assert "重试" in state["final_answer"].answer
    assert state["errors"]


def test_budget_actually_elapses():
    with request_deadline(0.05):
        assert deadline_exceeded() is False
        time.sleep(0.08)
        assert deadline_exceeded() is True
