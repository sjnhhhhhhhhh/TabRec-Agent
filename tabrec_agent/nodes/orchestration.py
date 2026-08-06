from tabrec_agent.schemas import MainAgentConfig
from tabrec_agent.state import AgentState


def prepare_run(state: AgentState) -> dict:
    # B owns this node: initialize main-agent bookkeeping before any tool call.
    return {
        "config": state.get("config") or MainAgentConfig(),
        "errors": state.get("errors", []),
        "retry_count": state.get("retry_count", {}),
        "route_history": [*state.get("route_history", []), "prepare_run"],
        "react_step": state.get("react_step", 0),
        "react_total_steps": state.get("react_total_steps", 0),
        "review_step": state.get("review_step", 0),
        "repair_feedback": state.get("repair_feedback", ""),
        "tool_observations": state.get("tool_observations", []),
        "explorer_observations": state.get("explorer_observations", []),
        "user_intervention_count": state.get("user_intervention_count", 0),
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


def mark_direct_compute_attempt(state: AgentState) -> dict:
    # B owns retry bookkeeping for the no-subagent baseline.
    retry_count = dict(state.get("retry_count", {}))
    retry_count["direct_compute"] = retry_count.get("direct_compute", 0) + 1
    return {
        "retry_count": retry_count,
        "route_history": [
            *state.get("route_history", []),
            f"direct_compute_attempt_{retry_count['direct_compute']}",
        ],
    }


def mark_react_attempt(state: AgentState) -> dict:
    """Start a fresh ReAct attempt and spend one unit of the retry budget.

    The per-attempt step counter restarts here so that a retry or an output
    repair gets a full exploration budget instead of inheriting an already
    exhausted one.
    """
    retry_count = dict(state.get("retry_count", {}))
    retry_count["react_loop"] = retry_count.get("react_loop", 0) + 1
    return {
        "retry_count": retry_count,
        "react_step": 0,
        "route_history": [
            *state.get("route_history", []),
            f"react_attempt_{retry_count['react_loop']}",
        ],
    }


def mark_react_step(state: AgentState) -> dict:
    # Steps inside one attempt; the retry budget is owned by mark_react_attempt.
    react_step = state.get("react_step", 0) + 1
    return {
        "react_step": react_step,
        "react_total_steps": state.get("react_total_steps", 0) + 1,
        "route_history": [
            *state.get("route_history", []),
            f"react_step_{react_step}",
        ],
    }


def mark_review_step(state: AgentState) -> dict:
    review_step = state.get("review_step", 0) + 1
    return {
        "review_step": review_step,
        "route_history": [
            *state.get("route_history", []),
            f"output_review_step_{review_step}",
        ],
    }
