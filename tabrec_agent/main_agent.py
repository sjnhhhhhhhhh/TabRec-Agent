from typing import Any
from typing import Literal

from .graph import build_graph
from .schemas import FinalAnswer, InputPayload, MainAgentConfig
from .state import AgentState

AgentMode = Literal["react", "subagent", "direct"]


class MainAgent:
    """Outer workflow agent that owns routing, retries, and module boundaries."""

    def __init__(
        self,
        config: MainAgentConfig | None = None,
        mode: AgentMode = "react",
    ) -> None:
        self.config = config or MainAgentConfig()
        self.mode = mode
        if mode not in {"react", "subagent", "direct"}:
            raise ValueError(f"Unsupported MainAgent mode: {mode}")
        self.app = build_graph()

    def invoke(self, payload: InputPayload) -> AgentState:
        return self.app.invoke(
            self.initial_state(payload),
            config={"recursion_limit": self.config.graph_recursion_limit},
        )

    def initial_state(self, payload: InputPayload) -> AgentState:
        return {
            "input": payload,
            "config": self.config,
            "errors": [],
            "retry_count": {},
            "route_history": [],
        }

    def answer(self, payload: InputPayload) -> FinalAnswer:
        result = self.invoke(payload)
        return result["final_answer"]

    def stream(self, payload: InputPayload) -> Any:
        return self.app.stream(
            self.initial_state(payload),
            config={"recursion_limit": self.config.graph_recursion_limit},
            stream_mode="updates",
        )
