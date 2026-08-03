from tabrec_agent.main_agent import MainAgent
from tabrec_agent.nodes.explore_candidates import explore_candidates
from tabrec_agent.nodes.react_loop import (
    _should_generate_chart_from_existing_result,
    _should_retry_chart_on_alternate_table,
    plan_react_action,
)
from tabrec_agent.nodes.route_intent import route_intent
from tabrec_agent.schemas import (
    CandidateExplorationReport,
    CandidateTableAssessment,
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    RetrievalHit,
    TableIR,
    TaskRoute,
    ToolObservation,
)


def _table(table_id: str, columns: list[str], rows: list[dict], **metadata) -> TableIR:
    return TableIR(
        table_id=table_id,
        workbook_id=f"{table_id}.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C10",
        title=table_id,
        columns=columns,
        rows=rows,
        metadata=metadata,
    )


def test_candidate_explorer_ranks_province_capable_table_first():
    weak = _table(
        "sales",
        ["城市", "销量"],
        [{"城市": "杭州", "销量": 10}],
    )
    strong = _table(
        "buildings",
        ["省份", "建筑数量"],
        [{"省份": "浙江", "建筑数量": 3}, {"省份": "江苏", "建筑数量": 5}],
    )
    state = {
        "input": InputPayload(
            user_query="统计各省份建筑数量并画柱状图",
            top_k=3,
            index_name="real_index",
        ),
        "config": MainAgentConfig(enable_candidate_explorer=True),
        "retrieved_tables": [weak, strong],
        "retrieval_hits": [
            RetrievalHit(table_id="sales", score=0.91, reason="lexical"),
            RetrievalHit(table_id="buildings", score=0.72, reason="lexical"),
        ],
        "tool_observations": [],
        "route_history": [],
    }

    update = explore_candidates(state)

    report = update["candidate_exploration"]
    assert report.explored_count == 2
    assert report.preferred_table_indices[0] == 1
    assert report.preferred_table_ids[0] == "buildings"
    assert update["tool_observations"][-1].tool_name == "explore_candidates"


def test_route_intent_keeps_quantity_extrema_as_calculate():
    result = route_intent(
        {"input": InputPayload(user_query="哪个项目的数量是最多的？")}
    )
    assert result["task_route"].operation == "calculate"
    assert result["task_route"].needs_calculation is True


def test_route_intent_marks_chart_requests():
    result = route_intent(
        {"input": InputPayload(user_query="请画一个各省份建筑数量柱状图")}
    )
    assert result["task_route"].operation == "visualize"
    assert result["task_route"].needs_chart is True


def test_failed_chart_retries_alternate_candidate():
    spec = QuerySpec(
        operation="visualize",
        target_table_index=0,
        target_table_indices=[0, 1],
        x_column="省份",
        y_column="建筑数量",
        aggregation="count",
        output_format="chart",
        confidence=0.8,
    )
    state = {
        "input": InputPayload(user_query="画各省份数量图", index_name="mock_excel_index"),
        "config": MainAgentConfig(planner_provider="rule"),
        "task_route": TaskRoute(
            operation="visualize",
            confidence=0.9,
            needs_chart=True,
            needs_calculation=True,
        ),
        "query_spec": spec,
        "retrieved_tables": [
            _table("weak", ["城市", "数量"], [{"城市": "杭州", "数量": 1}]),
            _table("strong", ["省份", "数量"], [{"省份": "浙江", "数量": 2}]),
        ],
        "candidate_exploration": CandidateExplorationReport(
            explored_count=2,
            preferred_table_indices=[0, 1],
            preferred_table_ids=["weak", "strong"],
            assessments=[
                CandidateTableAssessment(
                    table_index=0,
                    table_id="weak",
                    score=0.2,
                    supports_query=False,
                ),
                CandidateTableAssessment(
                    table_index=1,
                    table_id="strong",
                    score=0.9,
                    supports_query=True,
                ),
            ],
        ),
        "tool_observations": [
            ToolObservation(
                tool_name="generate_chart",
                success=False,
                message="missing province",
                data={"table_index": 0},
            )
        ],
        "react_step": 1,
        "route_history": [],
    }

    assert _should_retry_chart_on_alternate_table(state, spec) is True
    assert _should_generate_chart_from_existing_result(state, spec) is True
    planned = plan_react_action(state)
    assert planned["pending_action"].tool_name == "replan"
    assert planned["pending_action"].args["target_table_index"] == 1


def test_subagent_mode_enables_explorer_first_config():
    agent = MainAgent(mode="subagent")
    assert agent.config.enable_candidate_explorer is True
    assert agent.config.max_source_explorations >= 3
    assert agent.config.exploration_confidence_threshold <= 0.72
