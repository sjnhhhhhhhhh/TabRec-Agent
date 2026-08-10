from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver

from tabrec_agent.deadline import DeadlineExceeded, request_deadline
from tabrec_agent.main_agent import MainAgent
from tabrec_agent.metrics import collect_request_metrics
from tabrec_agent import prom_metrics
from tabrec_agent.schemas import (
    AgentError,
    ComputeResult,
    FinalAnswer,
    InputPayload,
    MainAgentConfig,
)

NodeCallback = Callable[
    [str, dict[str, Any], dict[str, Any], int],
    None,
]


GRAPH_CHECKPOINTER = InMemorySaver()
PENDING_PERFORMANCE: dict[str, dict[str, Any]] = {}
PENDING_REACT_ENGINES: dict[str, Literal["legacy", "langchain"]] = {}
PENDING_STARTED_AT: dict[str, float] = {}
# An interrupted run that is never resumed — the user closed the tab — would
# otherwise keep its performance record, engine choice, and checkpointer thread
# forever. Nothing else ever removes them.
PENDING_TTL_SECONDS = 3600.0


def _expire_pending(now: float | None = None) -> list[str]:
    """Drop interrupted runs that were never resumed."""
    now = time.monotonic() if now is None else now
    expired = [
        thread_id
        for thread_id, started in PENDING_STARTED_AT.items()
        if now - started > PENDING_TTL_SECONDS
    ]
    for thread_id in expired:
        _forget_pending(thread_id)
    return expired


def _forget_pending(thread_id: str) -> None:
    PENDING_PERFORMANCE.pop(thread_id, None)
    PENDING_REACT_ENGINES.pop(thread_id, None)
    PENDING_STARTED_AT.pop(thread_id, None)
    try:
        GRAPH_CHECKPOINTER.delete_thread(thread_id)
    except Exception:  # noqa: BLE001 - a thread that was never written
        pass


def _default_react_engine() -> Literal["legacy", "langchain"]:
    return (
        "legacy"
        if os.environ.get("TABREC_REACT_ENGINE", "langchain").strip().lower()
        == "legacy"
        else "langchain"
    )


def _resolve_react_engine(
    payload: InputPayload | None,
    *,
    thread_id: str,
    requested_engine: Literal["legacy", "langchain"] | None = None,
) -> Literal["legacy", "langchain"]:
    if payload is None and thread_id in PENDING_REACT_ENGINES:
        return PENDING_REACT_ENGINES[thread_id]
    if payload is not None and payload.index_name.startswith("mock"):
        # Every legacy node short-circuits on a mock index; the Pro path has no
        # such guard and would issue real paid calls for a mock request.
        return "legacy"
    if requested_engine is not None:
        return requested_engine
    if payload is not None and payload.react_engine is not None:
        return payload.react_engine
    return PENDING_REACT_ENGINES.get(thread_id, _default_react_engine())


def execute_agent(
    payload: InputPayload | None,
    on_node: NodeCallback | None = None,
    config: MainAgentConfig | None = None,
    *,
    thread_id: str | None = None,
    resume_value: Any | None = None,
    react_engine: Literal["legacy", "langchain"] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one graph run and collect node, phase and LLM metrics."""

    if payload is None and resume_value is None:
        raise ValueError("payload is required for a new agent run")

    started_at = time.monotonic()
    previous_node_at = started_at
    run_thread_id = thread_id or uuid.uuid4().hex
    previous_performance = (
        PENDING_PERFORMANCE.get(run_thread_id) if resume_value is not None else None
    )
    effective_config = config or MainAgentConfig(
        react_engine=_resolve_react_engine(
            payload,
            thread_id=run_thread_id,
            requested_engine=react_engine,
        )
    )
    agent = MainAgent(
        mode="react",
        config=effective_config,
        checkpointer=GRAPH_CHECKPOINTER,
    )
    if resume_value is None:
        assert payload is not None
        live_state = agent.initial_state(payload)
        stream = agent.stream(payload, thread_id=run_thread_id)
    else:
        if not thread_id:
            raise ValueError("thread_id is required when resuming an agent run")
        live_state = agent.saved_state(run_thread_id)
        if not live_state:
            raise ValueError("pending agent run not found or expired")
        stream = agent.resume(run_thread_id, resume_value)

    interrupted = False
    timed_out = False

    with collect_request_metrics() as metrics, request_deadline(
        effective_config.request_deadline_seconds
    ), prom_metrics.track_in_flight():
        try:
            for chunk in stream:
                if "__interrupt__" in chunk:
                    interrupts = chunk.get("__interrupt__") or ()
                    pending = interrupts[0].value if interrupts else {}
                    live_state["pending_disambiguation"] = pending
                    interrupted = True
                    continue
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
        except DeadlineExceeded:
            # Degrade rather than 504. By this point the run has already paid for
            # retrieval and some number of stages, and live_state carries their
            # output; throwing it away would bill the user for nothing. The graph
            # cannot be resumed, so this is the one place the partial result is
            # turned into an answer.
            timed_out = True
            _degrade_to_partial_answer(live_state)
        except BaseException as error:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            error.performance = metrics.snapshot(elapsed_ms)
            # A failed run is not resumable, so its checkpoint is dead weight.
            # This used to re-raise directly, which meant the thread was never
            # deleted and — because it was never added to PENDING_STARTED_AT —
            # never became eligible for TTL expiry either. Every backend error
            # leaked one full AgentState, tables and message history included.
            _forget_pending(run_thread_id)
            _expire_pending()
            prom_metrics.publish_request(
                error.performance,
                engine=effective_config.react_engine,
                outcome="error",
            )
            _publish_checkpoint_residency()
            raise

        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        performance = metrics.snapshot(elapsed_ms)

    if previous_performance:
        performance = _merge_performance(previous_performance, performance)

    performance["thread_id"] = run_thread_id
    if interrupted:
        performance["status"] = "awaiting_selection"
    elif timed_out:
        performance["status"] = "deadline_exceeded"
    else:
        performance["status"] = "complete"
    if interrupted:
        PENDING_PERFORMANCE[run_thread_id] = performance
        PENDING_REACT_ENGINES[run_thread_id] = effective_config.react_engine
        PENDING_STARTED_AT[run_thread_id] = time.monotonic()
    else:
        _forget_pending(run_thread_id)
    _expire_pending()

    prom_metrics.publish_request(
        performance,
        engine=effective_config.react_engine,
        outcome=_metrics_outcome(performance["status"], live_state),
    )
    _publish_checkpoint_residency()

    return live_state, performance


def _metrics_outcome(status: str, live_state: dict[str, Any]) -> str:
    """Separate "the graph finished" from "the user got an answer".

    A run that gives up — retrieval landed on the wrong sheet, the plan blocked —
    still terminates normally, so reporting its status verbatim would file it under
    "complete" and hide the failure mode most worth alerting on. The status field
    itself is the API contract and stays untouched.
    """

    if status != "complete":
        return status
    answer = live_state.get("final_answer")
    if answer is None or getattr(answer, "confidence", 0.0) <= 0.0:
        return "unanswered"
    return "complete"


def _publish_checkpoint_residency() -> None:
    """Export how many checkpoints the process is holding.

    This is the acceptance signal for the leak fix: the series has to plateau
    under sustained traffic instead of climbing with request count.
    """

    storage = getattr(GRAPH_CHECKPOINTER, "storage", None)
    if storage is not None:
        prom_metrics.set_checkpoints_resident(len(storage))


TIMEOUT_NOTICE = "（本次回答因超出处理时限而提前结束，以下结论基于已完成的分析步骤，可能不完整。）"


def _degrade_to_partial_answer(live_state: dict[str, Any]) -> None:
    """Turn whatever the cut-off run established into a labelled partial answer.

    Deliberately does no model call: the budget is gone, which is why we are here.
    The Pro plan's ``facts`` are the useful salvage — they are the tool-grounded
    findings each completed stage reported, so they read as an answer even though
    nothing synthesized them.
    """

    live_state["errors"] = [
        *(live_state.get("errors") or []),
        AgentError(node="execute_agent", message="request wall-clock budget exhausted"),
    ]

    existing = live_state.get("final_answer")
    if existing is not None and getattr(existing, "answer", "").strip():
        live_state["final_answer"] = existing.model_copy(
            update={
                "answer": f"{TIMEOUT_NOTICE}\n\n{existing.answer}",
                "confidence": min(getattr(existing, "confidence", 0.5), 0.4),
            }
        )
        return

    plan = live_state.get("task_plan")
    findings = list(getattr(plan, "facts", []) or [])
    if plan is not None:
        findings.extend(
            step.observation
            for step in plan.steps
            if step.status == "completed" and step.observation
        )
    compute = live_state.get("compute_result")
    if not findings and compute is not None and getattr(compute, "value", None):
        findings = [str(compute.value)]

    body = (
        "\n".join(f"- {finding}" for finding in dict.fromkeys(findings))
        if findings
        else "本次请求在完成任何可用分析前即已超时，请缩小问题范围后重试。"
    )
    live_state["final_answer"] = FinalAnswer(
        answer=f"{TIMEOUT_NOTICE}\n\n{body}",
        confidence=0.3 if findings else 0.0,
        citations=list(getattr(compute, "cited_cells", []) or []),
    )
    if compute is None:
        live_state["compute_result"] = ComputeResult(
            success=False,
            error="request wall-clock budget exhausted",
        )


def _merge_performance(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Combine active compute time across an interrupt/resume boundary."""

    previous_llm = previous.get("llm") or {}
    current_llm = current.get("llm") or {}
    phases = {
        phase: int((previous.get("phase_elapsed_ms") or {}).get(phase, 0))
        + int((current.get("phase_elapsed_ms") or {}).get(phase, 0))
        for phase in ("retrieval", "planning", "execution", "synthesis")
    }
    return {
        "total_elapsed_ms": int(previous.get("total_elapsed_ms", 0))
        + int(current.get("total_elapsed_ms", 0)),
        "phase_elapsed_ms": phases,
        "nodes": [*(previous.get("nodes") or []), *(current.get("nodes") or [])],
        "llm": {
            "call_count": int(previous_llm.get("call_count", 0))
            + int(current_llm.get("call_count", 0)),
            "successful_calls": int(previous_llm.get("successful_calls", 0))
            + int(current_llm.get("successful_calls", 0)),
            "prompt_tokens": int(previous_llm.get("prompt_tokens", 0))
            + int(current_llm.get("prompt_tokens", 0)),
            "completion_tokens": int(previous_llm.get("completion_tokens", 0))
            + int(current_llm.get("completion_tokens", 0)),
            "total_tokens": int(previous_llm.get("total_tokens", 0))
            + int(current_llm.get("total_tokens", 0)),
            "calls": [
                *(previous_llm.get("calls") or []),
                *(current_llm.get("calls") or []),
            ],
        },
        "token_scope": current.get("token_scope") or previous.get("token_scope"),
    }


def phase_for_node(node_name: str) -> str:
    if node_name in {
        "prepare_run",
        "resolve_follow_up",
        "mark_retrieval_attempt",
        "retrieve_tables",
        "resolve_retrieval_ambiguity",
        "profile_source_candidates",
    }:
        return "retrieval"
    if node_name in {
        "route_intent",
        "build_rag_context",
        "select_source_with_react",
        "resolve_source_selection",
        "mark_react_attempt",
        "mark_react_step",
        "plan_react_action",
        "prepare_output_repair",
        "prepare_langchain_retry",
    }:
        return "planning"
    if node_name in {
        "execute_react_action",
        "verify",
        "langchain_react",
        "verify_langchain_react",
    }:
        return "execution"
    return "synthesis"
