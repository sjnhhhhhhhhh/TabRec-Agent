"""One function decides whether to leave the deterministic plan.

That decision used to live in three overlapping places whose conditions had
drifted apart. These tests pin the precedence so a threshold change cannot
silently reroute the graph, and record the routing consequence the split was
hiding: the model controller is evaluated before the explorer, and their
conditions overlap, so the Explorer subgraph is reachable only in the narrow
case where the controller declines.
"""

import itertools

import pytest

import tabrec_agent.integrations.qwen_planner as qwen_planner
from tabrec_agent.nodes.react_loop import EXECUTION_MODES, decide_execution_mode
from tabrec_agent.schemas import (
    ArtifactReview,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    TableIR,
    ToolObservation,
)


@pytest.fixture(autouse=True)
def planner_available(monkeypatch):
    monkeypatch.setattr(qwen_planner, "planner_available", lambda config: True)


def _table(parser_issues: bool = False) -> TableIR:
    return TableIR(
        table_id="t",
        workbook_id="/tmp/w.xlsx",
        sheet_id="s",
        sheet_name="s",
        cell_range="A1:B2",
        columns=["城市", "投资"],
        rows=[{"城市": "上海", "投资": 1}],
        metadata={"parser_issues": ["merged header"] if parser_issues else []},
    )


def _spec(confidence: float = 0.9, validated: bool = True, **overrides) -> QuerySpec:
    return QuerySpec(
        operation="lookup",
        target_table_index=0,
        execution_strategy="structured",
        confidence=confidence,
        structural_confidence=confidence,
        validation_checks={"ok": True} if validated else {"ok": False},
        **overrides,
    )


def _state(spec: QuerySpec, **overrides) -> dict:
    return {
        "input": InputPayload(user_query="q", index_name="real_index"),
        "config": MainAgentConfig(),
        "retrieved_tables": [_table()],
        "query_spec": spec,
        "tool_observations": [],
        "repair_feedback": "",
        "route_history": [],
        "errors": [],
        **overrides,
    }


def test_a_validated_plan_stays_deterministic():
    assert decide_execution_mode(_state(_spec()), _spec()) == "deterministic"


def test_source_selection_outranks_everything_below_it():
    spec = _spec(confidence=0.2)
    mode = decide_execution_mode(
        _state(spec), spec, source_action=ReActAction(tool_name="ask_user_select_table", rationale="pick one")
    )

    assert mode == "source_selection"


def test_low_confidence_reaches_the_model_controller():
    spec = _spec(confidence=0.2)

    assert decide_execution_mode(_state(spec), spec) == "model_controller"


def test_a_damaged_header_leaves_the_deterministic_plan():
    spec = _spec()
    state = _state(spec, retrieved_tables=[_table(parser_issues=True)])

    assert decide_execution_mode(state, spec) != "deterministic"


def test_review_repair_feedback_replans():
    spec = _spec()
    state = _state(
        spec,
        repair_feedback="缺少单位",
        artifact_review=ArtifactReview(passed=False, reason="r", repair_target="plan"),
        config=MainAgentConfig(planner_provider="rule"),
    )

    assert decide_execution_mode(state, spec) == "repair_from_review"


def test_clarify_when_exploration_and_a_replan_both_failed():
    from tabrec_agent.schemas import ExplorationReport

    spec = _spec(confidence=0.2)
    state = _state(
        spec,
        config=MainAgentConfig(planner_provider="rule"),
        exploration_report=ExplorationReport(status="unresolved", reason="r", recommended_action="replan"),
        tool_observations=[
            ToolObservation(tool_name="inspect_region", success=True, message="m"),
            ToolObservation(
                tool_name="exploration_report_applied", success=False, message="m"
            ),
        ],
    )

    assert decide_execution_mode(state, spec) == "clarify_after_exploration"


def test_every_mode_is_a_declared_one():
    """The grid that originally exposed the three-way split.

    It also records the finding: with a planner available, `explore` wins in
    exactly one of the 32 condition combinations, because `model_controller` is
    checked first and their conditions overlap.
    """
    seen = set()
    explore_hits = 0
    for low_conf, damaged, validated, failed, repair in itertools.product(
        [True, False], repeat=5
    ):
        spec = _spec(confidence=0.3 if low_conf else 0.9, validated=validated)
        observations = (
            [ToolObservation(tool_name="run_calculation", success=False, message="m")]
            if failed
            else []
        )
        state = _state(
            spec,
            retrieved_tables=[_table(parser_issues=damaged)],
            tool_observations=observations,
            repair_feedback="fix it" if repair else "",
        )
        mode = decide_execution_mode(state, spec)
        seen.add(mode)
        explore_hits += mode == "explore"

    assert seen <= set(EXECUTION_MODES)
    assert explore_hits == 1, (
        "the Explorer subgraph is reachable in only one of 32 combinations; "
        "change this number deliberately, with a benchmark to back it"
    )
