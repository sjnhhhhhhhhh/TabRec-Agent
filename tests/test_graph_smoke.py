from tabrec_agent.graph import build_graph
from tabrec_agent.schemas import InputPayload


def test_mock_graph_runs_end_to_end():
    app = build_graph()
    result = app.invoke(
        {
            "input": InputPayload(
                file_path="examples/mock_report.pdf",
                file_type="pdf",
                user_query="2024 revenue growth?",
            ),
            "errors": [],
            "retry_count": {},
        }
    )

    assert result["final_answer"].answer
    assert result["verification"].passed is True
