from langgraph.graph import END, START, StateGraph

from .nodes import (
    build_rag_context,
    call_compute_agent,
    mark_compute_attempt,
    mark_retrieval_attempt,
    prepare_run,
    retrieve_tables,
    synthesize,
    verify,
)
from .schemas import MainAgentConfig
from .state import AgentState


def route_after_retrieval(state: AgentState) -> str:
    if state.get("retrieval_hits"):
        return "has_hits"
    return "no_hits"


def route_after_verification(state: AgentState) -> str:
    verification = state.get("verification")
    if verification is None or verification.passed:
        return "finish"

    retry_target = verification.retry_target
    retry_count = state.get("retry_count", {})
    config = state.get("config") or MainAgentConfig()

    if retry_target == "retrieve_tables":
        if retry_count.get("retrieve_tables", 0) <= config.max_retries:
            return "retry_retrieval"
        return "finish"

    if retry_target == "call_compute_agent":
        if retry_count.get("call_compute_agent", 0) <= config.max_retries:
            return "retry_compute"
        return "finish"

    return "finish"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("prepare_run", prepare_run)
    graph.add_node("mark_retrieval_attempt", mark_retrieval_attempt)
    graph.add_node("retrieve_tables", retrieve_tables)
    graph.add_node("build_rag_context", build_rag_context)
    graph.add_node("mark_compute_attempt", mark_compute_attempt)
    graph.add_node("call_compute_agent", call_compute_agent)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "prepare_run")
    graph.add_edge("prepare_run", "mark_retrieval_attempt")
    graph.add_edge("mark_retrieval_attempt", "retrieve_tables")
    graph.add_conditional_edges(
        "retrieve_tables",
        route_after_retrieval,
        {
            "has_hits": "build_rag_context",
            "no_hits": "synthesize",
        },
    )
    graph.add_edge("build_rag_context", "mark_compute_attempt")
    graph.add_edge("mark_compute_attempt", "call_compute_agent")
    graph.add_edge("call_compute_agent", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            "retry_retrieval": "mark_retrieval_attempt",
            "retry_compute": "mark_compute_attempt",
            "finish": "synthesize",
        },
    )
    graph.add_edge("synthesize", END)

    return graph.compile()
