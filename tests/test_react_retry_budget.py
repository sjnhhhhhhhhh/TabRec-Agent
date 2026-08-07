"""Exploration steps must not consume the retry budget, and a failed output
repair must never leave the user worse off than no repair at all."""

from tabrec_agent.graph import route_after_verification
from tabrec_agent.nodes.orchestration import mark_react_attempt, mark_react_step
from tabrec_agent.nodes.output_review import prepare_output_repair
from tabrec_agent.nodes.react_loop import plan_react_action
from tabrec_agent.nodes.synthesize import synthesize
from tabrec_agent.schemas import (
    ArtifactReview,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
    RetrievalHit,
    TableIR,
    VerificationResult,
)


def _run_attempt(state: dict, steps: int) -> dict:
    state = {**state, **mark_react_attempt(state)}
    for _ in range(steps):
        state = {**state, **mark_react_step(state)}
    return state


def _verify_failed(state: dict, config: MainAgentConfig) -> str:
    return route_after_verification(
        {
            "verification": VerificationResult(
                passed=False,
                reason="not grounded",
                retry_target="react_loop",
            ),
            "retry_count": state["retry_count"],
            "config": config,
        }
    )


def test_exploration_steps_do_not_spend_the_retry_budget():
    config = MainAgentConfig()
    state = _run_attempt({"retry_count": {}, "route_history": []}, steps=6)

    assert state["react_step"] == 6
    # Six exploration steps still count as a single attempt.
    assert state["retry_count"]["react_loop"] == 1
    assert _verify_failed(state, config) == "retry_react"


def test_retry_budget_is_counted_in_attempts_and_still_terminates():
    config = MainAgentConfig(max_retries=2)
    state = {"retry_count": {}, "route_history": []}

    for expected_attempt in (1, 2):
        state = _run_attempt(state, steps=5)
        assert state["retry_count"]["react_loop"] == expected_attempt
        assert _verify_failed(state, config) == "retry_react"

    state = _run_attempt(state, steps=5)
    assert state["retry_count"]["react_loop"] == 3
    assert _verify_failed(state, config) == "finish"


def test_a_new_attempt_restarts_the_per_attempt_step_budget():
    state = _run_attempt({"retry_count": {}, "route_history": []}, steps=8)
    assert state["react_step"] == 8

    state = {**state, **mark_react_attempt(state)}

    assert state["react_step"] == 0
    # The run-wide budget keeps accumulating so the graph still terminates.
    assert state["react_total_steps"] == 8


def _table() -> TableIR:
    return TableIR(
        table_id="revenue",
        workbook_id="/tmp/mock.xlsx",
        sheet_id="Revenue",
        sheet_name="Revenue",
        cell_range="A1:B3",
        columns=["year", "revenue"],
        rows=[{"year": 2023, "revenue": 100}, {"year": 2024, "revenue": 130}],
    )


def _planner_state(config: MainAgentConfig, **overrides) -> dict:
    return {
        "input": InputPayload(user_query="sum revenue", index_name="real_index"),
        "config": config,
        "retrieved_tables": [_table()],
        "retry_count": {},
        "route_history": [],
        "tool_observations": [],
        "errors": [],
        **overrides,
    }


def test_repair_attempt_can_actually_replan_after_a_long_first_attempt():
    config = MainAgentConfig()
    state = _run_attempt({"retry_count": {}, "route_history": []}, steps=9)

    # Before the fix the repair inherited react_step=9 and immediately finished.
    repaired = {**state, **mark_react_attempt(state)}
    repaired = {**repaired, **mark_react_step(repaired)}
    action = plan_react_action(_planner_state(config, **{
        "react_step": repaired["react_step"],
        "react_total_steps": repaired["react_total_steps"],
    }))["pending_action"]

    assert action.tool_name != "finish"


def test_run_wide_step_budget_still_stops_the_loop():
    config = MainAgentConfig(react_total_max_steps=4)
    action = plan_react_action(
        _planner_state(config, react_step=1, react_total_steps=5)
    )["pending_action"]

    assert action.tool_name == "finish"
    assert "run-wide" in action.rationale


def test_failed_repair_restores_the_pre_repair_answer():
    answer = FinalAnswer(answer="上海最高，120 亿元。", confidence=0.9)
    repair = prepare_output_repair(
        {
            "artifact_review": ArtifactReview(
                passed=False,
                reason="缺少单位",
                repair_target="plan",
            ),
            "final_answer": answer,
            "tool_observations": [],
            "route_history": [],
        }
    )

    assert repair["compute_result"] is None
    assert repair["repair_baseline_answer"] == answer

    # The repair attempt fails to rebuild an executable result.
    final = synthesize(
        {
            "compute_result": None,
            "repair_baseline_answer": repair["repair_baseline_answer"],
            "retrieval_hits": [RetrievalHit(table_id="t", score=1.0, reason="r")],
            "input": InputPayload(user_query="q"),
            "config": MainAgentConfig(),
        }
    )["final_answer"]

    assert final.answer == "上海最高，120 亿元。"
    assert final.confidence <= 0.5
    assert any("保留修复前的答案" in warning for warning in final.warnings)


def test_repair_baseline_keeps_the_first_grounded_answer():
    first = FinalAnswer(answer="第一版", confidence=0.9)
    second = FinalAnswer(answer="第二版", confidence=0.8)
    review = ArtifactReview(passed=False, reason="r", repair_target="plan")

    repair = prepare_output_repair(
        {
            "artifact_review": review,
            "final_answer": second,
            "repair_baseline_answer": first,
            "tool_observations": [],
            "route_history": [],
        }
    )

    assert repair["repair_baseline_answer"] == first


def test_synthesize_without_a_baseline_keeps_the_old_message():
    final = synthesize(
        {
            "compute_result": None,
            "retrieval_hits": [RetrievalHit(table_id="t", score=1.0, reason="r")],
            "input": InputPayload(user_query="q"),
            "config": MainAgentConfig(),
        }
    )["final_answer"]

    assert final.warnings == ["missing_compute_result"]
