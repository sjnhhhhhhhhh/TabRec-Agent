"""A benchmark record must say which engine produced it and what the agent did.

Without this, comparing engines means reverse-engineering route_history prefixes.
"""

import os

import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from benchmark.mimo_adapter import MiMoCase, build_prediction_record
from benchmark.run_mimo import _agent_config
from tabrec_agent.schemas import FinalAnswer, MainAgentConfig, ToolObservation


@pytest.fixture
def case(tmp_path):
    workbook = tmp_path / "sports.xlsx"
    workbook.touch()
    return MiMoCase(
        validation_id="chinese_1",
        language="chinese",
        category="Lookup",
        question="谁是班主任？",
        answer="唐娜",
        resolved_spreadsheet_paths=[str(workbook)],
    )


def _state(engine: str, **overrides) -> dict:
    return {
        "config": MainAgentConfig(react_engine=engine),
        "final_answer": FinalAnswer(answer="唐娜", confidence=0.9),
        "tool_observations": [],
        "route_history": [],
        "errors": [],
        "retrieved_tables": [],
        **overrides,
    }


def test_record_names_the_engine_that_produced_it(case):
    for engine in ("legacy", "langchain"):
        record = build_prediction_record(case, _state(engine), {})
        assert record["react_engine"] == engine


def test_trace_is_omitted_unless_requested(case):
    record = build_prediction_record(case, _state("legacy"), {})

    assert record["tool_trace"] is None


def test_legacy_trace_reports_each_observation(case):
    state = _state(
        "legacy",
        tool_observations=[
            ToolObservation(
                tool_name="run_calculation",
                success=False,
                message="boom",
                data={"error": "bad column"},
            ),
            ToolObservation(
                tool_name="replan", success=True, message="ok", data={"fixed": True}
            ),
        ],
    )

    trace = build_prediction_record(case, state, {}, include_trace=True)["tool_trace"]

    assert [(item["name"], item["success"]) for item in trace] == [
        ("run_calculation", False),
        ("replan", True),
    ]


def test_pro_trace_reports_the_arguments_the_model_chose(case):
    state = _state(
        "langchain",
        react_messages=[
            HumanMessage(content="task"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_pandas_analysis",
                        "args": {"code": "result = 1"},
                        "id": "c1",
                    }
                ],
            ),
            ToolMessage(
                content='{"success": false, "error": "no column"}',
                tool_call_id="c1",
                name="run_pandas_analysis",
            ),
        ],
    )

    trace = build_prediction_record(case, state, {}, include_trace=True)["tool_trace"]

    assert trace[0]["kind"] == "tool_call"
    assert trace[0]["args"] == {"code": "result = 1"}
    assert trace[1]["kind"] == "tool_result"
    assert "no column" in trace[1]["content"]


def test_trace_content_is_truncated(case):
    state = _state(
        "legacy",
        tool_observations=[
            ToolObservation(
                tool_name="inspect_table",
                success=True,
                message="ok",
                data={"rows": ["x" * 5000]},
            )
        ],
    )

    trace = build_prediction_record(
        case, state, {}, include_trace=True, trace_content_limit=100
    )["tool_trace"]

    assert len(trace[0]["content"]) == 100
    assert trace[0]["truncated"] is True


def test_runner_config_carries_the_requested_engine():
    assert _agent_config(False, "langchain").react_engine == "langchain"
    assert _agent_config(False, "legacy").react_engine == "legacy"
    assert _agent_config(True, "langchain").react_engine == "langchain"


def test_rule_only_also_disables_the_header_parser_model():
    os.environ.pop("TABREC_HEADER_PARSER_MODE", None)

    config = _agent_config(True, "legacy")

    # The header parser reads the environment, not the config, so --rule-only
    # was still spending tokens on it before this was wired up.
    assert os.environ["TABREC_HEADER_PARSER_MODE"] == "rule"
    assert config.planner_provider == "rule"
    assert config.enable_llm_synthesis is False
    assert config.enable_llm_review is False
