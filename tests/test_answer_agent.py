import importlib

from tabrec_agent.nodes.answer_agent import answer_agent
from tabrec_agent.schemas import (
    ComputeResult,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
    RetrievalHit,
)


def test_answer_agent_rewrites_grounded_draft_as_a_forced_graph_node(monkeypatch):
    answer_agent_module = importlib.import_module("tabrec_agent.nodes.answer_agent")
    monkeypatch.setattr(
        answer_agent_module,
        "_write_answer",
        lambda state, draft: "这是主 Agent 根据可信底稿组织后的回答。",
    )
    state = {
        "input": InputPayload(
            user_query="请解释结果",
            index_name="real_index",
        ),
        "config": MainAgentConfig(enable_llm_synthesis=True),
        "retrieval_hits": [RetrievalHit(table_id="table-1", score=0.9)],
        "compute_result": ComputeResult(value=1, success=True),
        "final_answer": FinalAnswer(
            answer="可信事实底稿",
            confidence=0.9,
        ),
        "errors": [],
    }

    update = answer_agent(state)

    assert update["final_answer"].answer == "这是主 Agent 根据可信底稿组织后的回答。"
    assert update["final_answer"].confidence == 0.9
