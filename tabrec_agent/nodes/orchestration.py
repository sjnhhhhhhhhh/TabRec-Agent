from tabrec_agent.schemas import MainAgentConfig
from tabrec_agent.state import AgentState


def prepare_run(state: AgentState) -> dict:
    # B owns this node: initialize main-agent bookkeeping before any tool call.
    return {
        "config": state.get("config") or MainAgentConfig(),
        "errors": state.get("errors", []),
        "retry_count": state.get("retry_count", {}),
        "route_history": [*state.get("route_history", []), "prepare_run"],
    }


def mark_retrieval_attempt(state: AgentState) -> dict:
    # B owns retry bookkeeping. A's retrieval node should not mutate counters.
    retry_count = dict(state.get("retry_count", {}))
    retry_count["retrieve_tables"] = retry_count.get("retrieve_tables", 0) + 1
    return {
        "retry_count": retry_count,
        "route_history": [
            *state.get("route_history", []),
            f"retrieve_tables_attempt_{retry_count['retrieve_tables']}",
        ],
    }


def mark_compute_attempt(state: AgentState) -> dict:
    # B owns retry bookkeeping. C's compute subagent should not mutate counters.
    retry_count = dict(state.get("retry_count", {}))
    retry_count["call_compute_agent"] = retry_count.get("call_compute_agent", 0) + 1
    return {
        "retry_count": retry_count,
        "route_history": [
            *state.get("route_history", []),
            f"call_compute_agent_attempt_{retry_count['call_compute_agent']}",
        ],
    }
