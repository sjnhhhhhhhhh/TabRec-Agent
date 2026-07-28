from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from tabrec_agent.main_agent import MainAgent
from tabrec_agent.metrics import collect_request_metrics
from tabrec_agent.schemas import InputPayload, MainAgentConfig

NodeCallback = Callable[
    [str, dict[str, Any], dict[str, Any], int],
    None,
]


def execute_agent(
    payload: InputPayload,
    on_node: NodeCallback | None = None,
    config: MainAgentConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one graph run and collect node, phase and LLM metrics."""

    started_at = time.monotonic()
    previous_node_at = started_at
    agent = MainAgent(mode="react", config=config)
    live_state = agent.initial_state(payload)

    with collect_request_metrics() as metrics:
        try:
            for chunk in agent.stream(payload):
                for node_name, raw_update in chunk.items():
                    update = raw_update if isinstance(raw_update, dict) else {}
                    if update:
                        live_state.update(update)

                    now = time.monotonic()
                    metrics.record_node(
                        node_name,
                        phase_for_node(node_name),
                        int((now - previous_node_at) * 1000),
                    )
                    previous_node_at = now
                    if on_node is not None:
                        on_node(
                            node_name,
                            update,
                            live_state,
                            int((now - started_at) * 1000),
                        )
        except BaseException as error:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            error.performance = metrics.snapshot(elapsed_ms)
            raise

        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        performance = metrics.snapshot(elapsed_ms)

    return live_state, performance


def phase_for_node(node_name: str) -> str:
    if node_name in {
        "prepare_run",
        "mark_retrieval_attempt",
        "retrieve_tables",
    }:
        return "retrieval"
    if node_name in {
        "route_intent",
        "build_rag_context",
        "mark_react_step",
        "plan_react_action",
        "prepare_output_repair",
    }:
        return "planning"
    if node_name in {
        "execute_react_action",
        "verify",
    }:
        return "execution"
    return "synthesis"
