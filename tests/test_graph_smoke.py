from tabrec_agent.main_agent import MainAgent
from tabrec_agent.schemas import InputPayload


def test_mock_graph_runs_end_to_end():
    agent = MainAgent()
    result = agent.invoke(
        InputPayload(
            user_query="2024 revenue growth?",
            top_k=3,
            index_name="mock_excel_index",
        )
    )

    assert result["retrieval_hits"]
    assert result["rag_context"].context_text
    assert result["compute_result"].success is True
    assert result["verification"].passed is True
    assert result["final_answer"].answer
    assert result["retry_count"]["retrieve_tables"] == 1
    assert result["retry_count"]["call_compute_agent"] == 1
    assert result["route_history"] == [
        "prepare_run",
        "retrieve_tables_attempt_1",
        "call_compute_agent_attempt_1",
    ]
