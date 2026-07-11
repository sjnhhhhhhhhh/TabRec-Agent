from typing import Any

from .graph import build_graph
from .schemas import FinalAnswer, InputPayload, MainAgentConfig
from .state import AgentState


class MainAgent:
    """Outer workflow agent that owns routing, retries, and module boundaries."""

    def __init__(self, config: MainAgentConfig | None = None) -> None:
        self.config = config or MainAgentConfig()
        self.app = build_graph()

    def invoke(self, payload: InputPayload) -> AgentState:
        initial_state: AgentState = {
            "input": payload,
            "config": self.config,
            "errors": [],
            "retry_count": {},
            "route_history": [],
        }
        return self.app.invoke(initial_state)

    def answer(self, payload: InputPayload) -> FinalAnswer:
        result = self.invoke(payload)
        return result["final_answer"]

    def stream(self, payload: InputPayload) -> Any:
        initial_state: AgentState = {
            "input": payload,
            "config": self.config,
            "errors": [],
            "retry_count": {},
            "route_history": [],
        }
        return self.app.stream(initial_state)
