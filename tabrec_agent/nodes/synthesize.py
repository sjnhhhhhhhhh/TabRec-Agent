from tabrec_agent.schemas import FinalAnswer
from tabrec_agent.state import AgentState


def synthesize(state: AgentState) -> dict:
    # TODO: Replace this mock with final answer generation.
    result = state["compute_result"]
    return {
        "final_answer": FinalAnswer(
            answer="Mock answer: 2024 revenue increased by 30% compared with 2023.",
            confidence=0.9,
            citations=result.cited_cells,
            warnings=[],
        )
    }
