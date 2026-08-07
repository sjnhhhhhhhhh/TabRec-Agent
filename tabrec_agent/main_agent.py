from typing import Any
from typing import Literal

from langgraph.types import Command

from .graph import build_graph, build_langchain_react_graph
from .schemas import FinalAnswer, InputPayload, MainAgentConfig
from .state import AgentState

AgentMode = Literal["react", "subagent", "direct"]


class MainAgent:
    """Outer workflow agent that owns routing, retries, and module boundaries."""

    def __init__(
        self,
        config: MainAgentConfig | None = None,
        mode: AgentMode = "react",
        checkpointer: Any | None = None,
    ) -> None:
        self.config = config or MainAgentConfig()
        self.mode = mode
        if mode not in {"react", "subagent", "direct"}:
            raise ValueError(f"Unsupported MainAgent mode: {mode}")
        self.app = (
            build_langchain_react_graph(checkpointer=checkpointer)
            if self.config.react_engine == "langchain"
            else build_graph(checkpointer=checkpointer)
        )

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

    def stream(self, payload: InputPayload, thread_id: str | None = None) -> Any:
        return self.app.stream(
            self.initial_state(payload),
            config=self._run_config(thread_id),
            stream_mode="updates",
        )

    def resume(self, thread_id: str, value: Any) -> Any:
        return self.app.stream(
            Command(resume=value),
            config=self._run_config(thread_id),
            stream_mode="updates",
        )

    def saved_state(self, thread_id: str) -> AgentState:
        snapshot = self.app.get_state(self._run_config(thread_id))
        return dict(snapshot.values)

    def _run_config(self, thread_id: str | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {
            "recursion_limit": self.config.graph_recursion_limit,
        }
        if thread_id:
            config["configurable"] = {"thread_id": thread_id}
        return config
