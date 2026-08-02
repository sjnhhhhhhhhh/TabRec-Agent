from tabrec_agent.main_agent import MainAgent
from tabrec_agent.nodes.route_intent import route_intent
from tabrec_agent.schemas import InputPayload


def test_mock_graph_runs_end_to_end():
    agent = MainAgent(mode="react")
    result = agent.invoke(
        InputPayload(
            user_query="2024 revenue growth?",
            top_k=3,
            index_name="mock_excel_index",
        )
    )

    assert result["retrieval_hits"]
    assert result["rag_context"].context_text
    assert result["task_route"].operation == "calculate"
    assert result["pending_action"].tool_name == "run_calculation"
    assert result["tool_observations"]
    assert result["compute_result"].success is True
    assert result["verification"].passed is True
    assert result["final_answer"].answer
    assert result["retry_count"]["retrieve_tables"] == 1
    assert result["retry_count"]["react_loop"] == 1
    assert result["artifact_review"].passed is True
    assert result["route_history"] == [
        "prepare_run",
        "follow_up:new_task",
        "retrieve_tables_attempt_1",
        "route_intent:calculate",
        "react_step_1",
        "plan_action:run_calculation",
        "execute_action:run_calculation",
        "output_review_step_1",
    ]


def test_project_quantity_extrema_is_not_misread_as_table_purpose():
    result = route_intent(
        {"input": InputPayload(user_query="哪个项目的数量是最多的？")}
    )

    assert result["task_route"].operation == "calculate"


def test_named_entity_percentage_difference_routes_to_compare():
    result = route_intent(
        {
            "input": InputPayload(
                user_query="今年运动会唐娜班比罗瑞班积分高百分之多少？"
            )
        }
    )

    assert result["task_route"].operation == "compare"


def test_visualize_graph_uses_chart_action():
    agent = MainAgent(mode="react")
    result = agent.invoke(
        InputPayload(
            user_query="Draw a revenue chart.",
            top_k=3,
            index_name="mock_excel_index",
        )
    )

    assert result["retrieval_hits"]
    assert result["rag_context"].context_text
    assert result["task_route"].operation == "visualize"
    assert result["pending_action"].tool_name == "generate_chart"
    assert result["compute_result"].success is True
    assert result["query_spec"].operation == "visualize"
    assert result["query_spec"].chart_type == "bar"
    assert result["verification"].passed is True
    assert result["final_answer"].answer
    assert result["retry_count"]["retrieve_tables"] == 1
    assert result["retry_count"]["react_loop"] == 1
    assert result["artifact_review"].passed is True


def test_legacy_modes_are_compatibility_aliases():
    for mode in ("subagent", "direct"):
        agent = MainAgent(mode=mode)
        result = agent.invoke(InputPayload(user_query="2024 revenue growth?", index_name="mock_excel_index"))
        assert result["task_route"].operation == "calculate"
        assert result["compute_result"].success is True


def test_calculation_tool_supports_sum_and_max():
    agent = MainAgent(mode="react")
    sum_result = agent.invoke(
        InputPayload(user_query="sum revenue", index_name="mock_excel_index")
    )
    assert sum_result["query_spec"].operation == "calculate"
    assert sum_result["query_spec"].aggregation == "sum"
    assert sum_result["compute_result"].value == 230

    max_result = agent.invoke(
        InputPayload(user_query="max revenue", index_name="mock_excel_index")
    )
    assert max_result["query_spec"].operation == "calculate"
    assert max_result["query_spec"].aggregation == "max"
    assert max_result["compute_result"].value == 130

    count_result = agent.invoke(
        InputPayload(user_query="count revenue rows", index_name="mock_excel_index")
    )
    assert count_result["query_spec"].operation == "calculate"
    assert count_result["query_spec"].aggregation == "count"
    assert count_result["compute_result"].value == 2
