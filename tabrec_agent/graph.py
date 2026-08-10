from langgraph.graph import END, START, StateGraph

from .charting import chart_data_is_renderable
from .nodes import (
    answer_agent,
    advance_pro_task_plan,
    build_rag_context,
    create_pro_task_plan,
    call_compute_agent,
    direct_compute,
    execute_react_action,
    mark_compute_attempt,
    mark_direct_compute_attempt,
    mark_react_attempt,
    mark_react_step,
    mark_pro_stage_run,
    mark_review_step,
    mark_retrieval_attempt,
    plan_react_action,
    prepare_answer_repair,
    prepare_pro_plan_retry,
    prepare_langchain_retry,
    prepare_output_repair,
    prepare_run,
    profile_source_candidates,
    resolve_retrieval_ambiguity,
    resolve_source_selection,
    revise_pro_task_plan,
    resolve_follow_up,
    retrieve_tables,
    route_intent,
    review_output,
    route_after_source_selection,
    route_after_pro_planning,
    route_after_pro_stage_budget,
    route_after_pro_plan_progress,
    route_after_pro_plan_revision,
    run_langchain_react,
    run_pro_plan_stage,
    select_source_with_react,
    synthesize,
    verify,
    verify_langchain_react,
)
from .schemas import MainAgentConfig
from .state import AgentState


def route_after_retrieval(state: AgentState) -> str:
    if not state.get("retrieval_hits"):
        return "no_hits"
    config = state.get("config") or MainAgentConfig()
    if (
        config.enable_retrieval_disambiguation
        and config.retrieval_disambiguation_strategy == "score"
    ):
        return "score_disambiguation"
    return "model_planner"


def route_after_basic_retrieval(state: AgentState) -> str:
    return "has_hits" if state.get("retrieval_hits") else "no_hits"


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

    if retry_target == "react_loop":
        if retry_count.get("react_loop", 0) <= config.max_retries:
            return "retry_react"
        return "finish"

    return "finish"


def route_after_direct_verification(state: AgentState) -> str:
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
        if retry_count.get("direct_compute", 0) <= config.max_retries:
            return "retry_direct_compute"
        return "finish"

    return "finish"


def route_after_react_action(state: AgentState) -> str:
    action = state.get("pending_action")
    result = state.get("compute_result")
    config = state.get("config") or MainAgentConfig()

    if result is not None and result.success:
        if _visualization_required(state) and not _has_renderable_chart(state):
            if state.get("react_step", 0) >= config.react_max_steps:
                return "verify"
            return "continue"
        return "verify"
    if result is not None and result.error == "clarification_required":
        return "verify"
    if action is not None and action.tool_name == "finish":
        return "verify"
    if state.get("react_step", 0) >= config.react_max_steps:
        return "verify"
    if action is not None and action.tool_name in {
        "inspect_table",
        "search_cells",
        "replan",
    }:
        return "continue"
    return "continue"


def _visualization_required(state: AgentState) -> bool:
    spec = state.get("query_spec")
    route = state.get("task_route")
    return bool(
        (spec is not None and spec.operation == "visualize")
        or (route is not None and route.needs_chart)
    )


def _has_renderable_chart(state: AgentState) -> bool:
    return any(
        item.tool_name == "generate_chart"
        and item.success
        and chart_data_is_renderable(item.data)
        for item in state.get("tool_observations", [])
    )


def route_after_output_review(state: AgentState) -> str:
    review = state.get("artifact_review")
    if review is None or review.passed:
        return "finish"
    if review.repair_target == "none":
        return "finish"
    if review.repair_target == "answer":
        return "resynthesize"
    return "repair"


def _out_of_retries(state: AgentState) -> str:
    """Where a ReAct run goes once it has stopped being worth retrying.

    answer_agent only *rewrites* an existing draft — given no final_answer it
    returns an empty update — and review_output has nothing to review either, so
    a run that never produced an answer used to reach END with no final_answer at
    all and the backend raised KeyError('final_answer'). synthesize is the node
    that turns a failed run into a user-facing explanation, which is how the
    legacy graph has always terminated; the Pro graph reached it only from the
    no-hits branch. Route there whenever there is no answer to hand onward.
    """

    return "review" if state.get("final_answer") is not None else "give_up"


def route_after_langchain_verification(state: AgentState) -> str:
    verification = state.get("verification")
    if verification is None or verification.passed:
        return _out_of_retries(state)
    config = state.get("config") or MainAgentConfig()
    if config.pro_hierarchical_plan_enabled:
        if state.get("pro_execution_mode") == "direct":
            if state.get("react_step", 0) <= config.max_retries:
                return "retry_direct"
            return _out_of_retries(state)
        plan = state.get("task_plan")
        if plan is None or plan.status == "blocked":
            return _out_of_retries(state)
        repairs = state.get("retry_count", {}).get("pro_output_repair", 0)
        if repairs < config.max_retries:
            return "retry_plan"
        return _out_of_retries(state)
    if state.get("react_step", 0) <= config.max_retries:
        return "retry"
    return _out_of_retries(state)


def route_after_langchain_review(state: AgentState) -> str:
    review = state.get("artifact_review")
    if review is None or review.passed or review.repair_target == "none":
        return "finish"
    config = state.get("config") or MainAgentConfig()
    if state.get("review_step", 0) >= config.output_review_max_steps:
        return "finish"
    plan = state.get("task_plan")
    if state.get("pro_execution_mode") != "direct" and (
        plan is None or plan.status == "blocked"
    ):
        return "finish"
    return (
        "retry_direct"
        if state.get("pro_execution_mode") == "direct"
        else "retry_plan"
    )


def build_react_graph(checkpointer=None):
    graph = StateGraph(AgentState)

    graph.add_node("prepare_run", prepare_run)
    graph.add_node("resolve_follow_up", resolve_follow_up)
    graph.add_node("mark_retrieval_attempt", mark_retrieval_attempt)
    graph.add_node("retrieve_tables", retrieve_tables)
    graph.add_node("resolve_retrieval_ambiguity", resolve_retrieval_ambiguity)
    graph.add_node("route_intent", route_intent)
    graph.add_node("build_rag_context", build_rag_context)
    graph.add_node("mark_react_attempt", mark_react_attempt)
    graph.add_node("mark_react_step", mark_react_step)
    graph.add_node("plan_react_action", plan_react_action)
    graph.add_node("execute_react_action", execute_react_action)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)
    graph.add_node("answer_agent", answer_agent)
    graph.add_node("mark_review_step", mark_review_step)
    graph.add_node("review_output", review_output)
    graph.add_node("prepare_output_repair", prepare_output_repair)
    graph.add_node("prepare_answer_repair", prepare_answer_repair)

    graph.add_edge(START, "prepare_run")
    graph.add_edge("prepare_run", "resolve_follow_up")
    graph.add_edge("resolve_follow_up", "mark_retrieval_attempt")
    graph.add_edge("mark_retrieval_attempt", "retrieve_tables")
    graph.add_conditional_edges(
        "retrieve_tables",
        route_after_retrieval,
        {
            "score_disambiguation": "resolve_retrieval_ambiguity",
            "model_planner": "route_intent",
            "no_hits": "synthesize",
        },
    )
    graph.add_edge("resolve_retrieval_ambiguity", "route_intent")
    graph.add_edge("route_intent", "build_rag_context")
    graph.add_edge("build_rag_context", "mark_react_attempt")
    graph.add_edge("mark_react_attempt", "mark_react_step")
    graph.add_edge("mark_react_step", "plan_react_action")
    graph.add_edge("plan_react_action", "execute_react_action")
    graph.add_conditional_edges(
        "execute_react_action",
        route_after_react_action,
        {
            "continue": "mark_react_step",
            "verify": "verify",
        },
    )
    graph.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            "retry_retrieval": "mark_retrieval_attempt",
            "retry_compute": "mark_react_attempt",
            "retry_react": "mark_react_attempt",
            "finish": "synthesize",
        },
    )
    graph.add_edge("synthesize", "answer_agent")
    graph.add_edge("answer_agent", "mark_review_step")
    graph.add_edge("mark_review_step", "review_output")
    graph.add_conditional_edges(
        "review_output",
        route_after_output_review,
        {
            "finish": END,
            "resynthesize": "prepare_answer_repair",
            "repair": "prepare_output_repair",
        },
    )
    graph.add_edge("prepare_answer_repair", "synthesize")
    graph.add_edge("prepare_output_repair", "mark_react_attempt")

    return graph.compile(checkpointer=checkpointer)


def build_langchain_react_graph(checkpointer=None):
    """Run a persistent outer plan whose stages are solved by local stock ReAct."""

    graph = StateGraph(AgentState)
    graph.add_node("prepare_run", prepare_run)
    graph.add_node("resolve_follow_up", resolve_follow_up)
    graph.add_node("mark_retrieval_attempt", mark_retrieval_attempt)
    graph.add_node("retrieve_tables", retrieve_tables)
    graph.add_node("resolve_retrieval_ambiguity", resolve_retrieval_ambiguity)
    graph.add_node("route_intent", route_intent)
    graph.add_node("build_rag_context", build_rag_context)
    graph.add_node("profile_source_candidates", profile_source_candidates)
    graph.add_node("select_source_with_react", select_source_with_react)
    graph.add_node("resolve_source_selection", resolve_source_selection)
    graph.add_node("mark_direct_react_step", mark_react_step)
    graph.add_node("run_langchain_react", run_langchain_react)
    graph.add_node("mark_react_step", mark_react_step)
    graph.add_node("create_pro_task_plan", create_pro_task_plan)
    graph.add_node("mark_pro_stage_run", mark_pro_stage_run)
    graph.add_node("run_pro_plan_stage", run_pro_plan_stage)
    graph.add_node("advance_pro_task_plan", advance_pro_task_plan)
    graph.add_node("revise_pro_task_plan", revise_pro_task_plan)
    graph.add_node("verify_langchain_react", verify_langchain_react)
    graph.add_node("prepare_pro_plan_retry", prepare_pro_plan_retry)
    graph.add_node("prepare_langchain_retry", prepare_langchain_retry)
    graph.add_node("mark_review_step", mark_review_step)
    graph.add_node("review_output", review_output)
    graph.add_node("synthesize", synthesize)
    graph.add_node("answer_agent", answer_agent)

    graph.add_edge(START, "prepare_run")
    graph.add_edge("prepare_run", "resolve_follow_up")
    graph.add_edge("resolve_follow_up", "mark_retrieval_attempt")
    graph.add_edge("mark_retrieval_attempt", "retrieve_tables")
    graph.add_conditional_edges(
        "retrieve_tables",
        route_after_retrieval,
        {
            "score_disambiguation": "resolve_retrieval_ambiguity",
            "model_planner": "route_intent",
            "no_hits": "synthesize",
        },
    )
    graph.add_edge("resolve_retrieval_ambiguity", "route_intent")
    graph.add_edge("route_intent", "build_rag_context")
    graph.add_edge("build_rag_context", "profile_source_candidates")
    graph.add_edge("profile_source_candidates", "select_source_with_react")
    graph.add_conditional_edges(
        "select_source_with_react",
        route_after_source_selection,
        {
            "selected": "create_pro_task_plan",
            "ask_user": "resolve_source_selection",
        },
    )
    graph.add_edge("resolve_source_selection", "create_pro_task_plan")
    graph.add_conditional_edges(
        "create_pro_task_plan",
        route_after_pro_planning,
        {
            "direct": "mark_direct_react_step",
            "planned": "mark_pro_stage_run",
        },
    )
    graph.add_edge("mark_direct_react_step", "run_langchain_react")
    graph.add_edge("run_langchain_react", "verify_langchain_react")
    graph.add_conditional_edges(
        "mark_pro_stage_run",
        route_after_pro_stage_budget,
        {"run": "run_pro_plan_stage", "verify": "verify_langchain_react"},
    )
    graph.add_edge("run_pro_plan_stage", "advance_pro_task_plan")
    graph.add_conditional_edges(
        "advance_pro_task_plan",
        route_after_pro_plan_progress,
        {
            "continue": "mark_pro_stage_run",
            "revise": "revise_pro_task_plan",
            "verify": "verify_langchain_react",
        },
    )
    graph.add_conditional_edges(
        "revise_pro_task_plan",
        route_after_pro_plan_revision,
        {
            "continue": "mark_pro_stage_run",
            "verify": "verify_langchain_react",
        },
    )
    graph.add_conditional_edges(
        "verify_langchain_react",
        route_after_langchain_verification,
        {
            # The Pro answer goes through the same answer-quality layer as
            # legacy: its raw text is the grounded draft answer_agent rewrites,
            # and only then is it reviewed. Skipping this was letting tool names
            # reach the user.
            "review": "answer_agent",
            # A run that produced no answer at all — the plan blocked, or the
            # retrieved tables could not answer the question. synthesize states
            # that in the user's language instead of letting the run end with an
            # empty state.
            "give_up": "synthesize",
            "retry_plan": "prepare_pro_plan_retry",
            "retry_direct": "prepare_langchain_retry",
        },
    )
    graph.add_edge("prepare_pro_plan_retry", "mark_pro_stage_run")
    graph.add_edge("prepare_langchain_retry", "mark_direct_react_step")
    graph.add_edge("answer_agent", "mark_review_step")
    graph.add_edge("mark_review_step", "review_output")
    graph.add_conditional_edges(
        "review_output",
        route_after_langchain_review,
        {
            "finish": END,
            "retry_plan": "prepare_pro_plan_retry",
            "retry_direct": "prepare_langchain_retry",
        },
    )
    # Reached by the no-hits branch and by a run that gave up. Neither has an
    # answer worth paying answer_agent to rewrite, so this ends the run.
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=checkpointer)


def build_subagent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("prepare_run", prepare_run)
    graph.add_node("resolve_follow_up", resolve_follow_up)
    graph.add_node("mark_retrieval_attempt", mark_retrieval_attempt)
    graph.add_node("retrieve_tables", retrieve_tables)
    graph.add_node("build_rag_context", build_rag_context)
    graph.add_node("mark_compute_attempt", mark_compute_attempt)
    graph.add_node("call_compute_agent", call_compute_agent)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)
    graph.add_node("answer_agent", answer_agent)

    graph.add_edge(START, "prepare_run")
    graph.add_edge("prepare_run", "resolve_follow_up")
    graph.add_edge("resolve_follow_up", "mark_retrieval_attempt")
    graph.add_edge("mark_retrieval_attempt", "retrieve_tables")
    graph.add_conditional_edges(
        "retrieve_tables",
        route_after_basic_retrieval,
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
    graph.add_edge("synthesize", "answer_agent")
    graph.add_edge("answer_agent", END)

    return graph.compile()


def build_direct_graph():
    graph = StateGraph(AgentState)

    graph.add_node("prepare_run", prepare_run)
    graph.add_node("resolve_follow_up", resolve_follow_up)
    graph.add_node("mark_retrieval_attempt", mark_retrieval_attempt)
    graph.add_node("retrieve_tables", retrieve_tables)
    graph.add_node("build_rag_context", build_rag_context)
    graph.add_node("mark_direct_compute_attempt", mark_direct_compute_attempt)
    graph.add_node("direct_compute", direct_compute)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)
    graph.add_node("answer_agent", answer_agent)

    graph.add_edge(START, "prepare_run")
    graph.add_edge("prepare_run", "resolve_follow_up")
    graph.add_edge("resolve_follow_up", "mark_retrieval_attempt")
    graph.add_edge("mark_retrieval_attempt", "retrieve_tables")
    graph.add_conditional_edges(
        "retrieve_tables",
        route_after_basic_retrieval,
        {
            "has_hits": "build_rag_context",
            "no_hits": "synthesize",
        },
    )
    graph.add_edge("build_rag_context", "mark_direct_compute_attempt")
    graph.add_edge("mark_direct_compute_attempt", "direct_compute")
    graph.add_edge("direct_compute", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_direct_verification,
        {
            "retry_retrieval": "mark_retrieval_attempt",
            "retry_direct_compute": "mark_direct_compute_attempt",
            "finish": "synthesize",
        },
    )
    graph.add_edge("synthesize", "answer_agent")
    graph.add_edge("answer_agent", END)

    return graph.compile()


def build_graph(checkpointer=None):
    return build_react_graph(checkpointer=checkpointer)
