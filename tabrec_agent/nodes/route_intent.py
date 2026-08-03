from __future__ import annotations

import re

from tabrec_agent.schemas import MainAgentConfig, TaskRoute
from tabrec_agent.state import AgentState


def route_intent(state: AgentState) -> dict:
    query = state["input"].resolved_user_query or state["input"].user_query
    rule_route = _rule_route_intent(query)
    config = state.get("config") or MainAgentConfig()
    route = rule_route

    if _should_use_llm_router(state, config, rule_route):
        try:
            from tabrec_agent.integrations.qwen_planner import (
                planner_available,
                route_task_intent,
            )

            if planner_available(config):
                llm_route = route_task_intent(
                    state["input"].contextual_query(),
                    config,
                    rule_hint=rule_route,
                )
                route = _merge_routes(rule_route, llm_route)
        except Exception:  # noqa: BLE001
            route = rule_route

    return {
        "task_route": route,
        "route_history": [
            *state.get("route_history", []),
            f"route_intent:{route.operation}",
        ],
    }


def _rule_route_intent(query: str) -> TaskRoute:
    normalized = query.lower()
    visualize_terms = (
        "图",
        "图表",
        "画",
        "可视化",
        "柱状",
        "折线",
        "饼图",
        "雷达",
        "散点",
        "chart",
        "plot",
        "visual",
        "histogram",
        "graph",
        "draw",
    )
    calculate_terms = (
        "计算",
        "统计",
        "总和",
        "合计",
        "平均",
        "最高",
        "最低",
        "多少个",
        "数量",
        "个数",
        "占比",
        "总和是",
        "sum",
        "average",
        "max",
        "min",
        "growth",
        "count",
        "total",
    )
    compare_terms = ("比较", "对比", "同比", "环比", "compare", "versus", "vs")
    summarize_terms = ("总结", "概括", "summary", "summarize")
    analyze_terms = (
        "分析",
        "解析",
        "关系",
        "关联",
        "相关",
        "趋势",
        "理解",
        "预测",
        "说明什么",
        "analyze",
        "analyse",
        "relationship",
        "correlation",
        "associated",
        "purpose",
        "predict",
        "forecast",
        "tell us",
        "main content",
    )
    analyze_phrases = ("表格目的", "主要目的", "用途", "用来做什么")
    relative_comparison = bool(
        re.search(r"比.{1,30}(?:高|低|多|少|增加|减少)", normalized)
        and ("百分之" in normalized or "%" in normalized or "多少" in normalized)
    )
    asks_quantity_extrema = bool(
        re.search(r"(最多|最少|最高|最低|最大|最小).{0,8}(数量|个数|值)?", query)
        or re.search(r"(数量|个数).{0,8}(最多|最少|最高|最低|最大|最小)", query)
    )

    if any(term in normalized for term in visualize_terms):
        return TaskRoute(
            operation="visualize",
            confidence=0.88,
            reason="Query asks for a chart or visualization.",
            needs_chart=True,
            needs_calculation=True,
        )
    if relative_comparison or any(term in normalized for term in compare_terms):
        return TaskRoute(
            operation="compare",
            confidence=0.8,
            reason="Query asks for a comparison.",
            needs_calculation=True,
        )
    if asks_quantity_extrema:
        return TaskRoute(
            operation="calculate",
            confidence=0.82,
            reason="Query asks for quantity extrema, not table purpose analysis.",
            needs_calculation=True,
        )
    if any(term in normalized for term in analyze_terms) or any(
        phrase in query for phrase in analyze_phrases
    ):
        return TaskRoute(
            operation="analyze",
            confidence=0.78,
            reason="Query asks for relationship analysis or evidence-based interpretation.",
            needs_calculation=True,
        )
    if any(term in normalized for term in calculate_terms):
        return TaskRoute(
            operation="calculate",
            confidence=0.78,
            reason="Query asks for numeric analysis.",
            needs_calculation=True,
        )
    if any(term in normalized for term in summarize_terms):
        return TaskRoute(
            operation="analyze",
            confidence=0.72,
            reason="Query asks for evidence-based table summarization.",
        )
    return TaskRoute(
        operation="lookup",
        confidence=0.6,
        reason="Default to table lookup.",
    )


def _should_use_llm_router(
    state: AgentState,
    config: MainAgentConfig,
    rule_route: TaskRoute,
) -> bool:
    if not config.enable_llm_intent_router:
        return False
    if config.planner_provider == "rule":
        return False
    if state["input"].index_name.startswith("mock"):
        return False
    if rule_route.confidence < 0.8:
        return True
    # Visualization and comparison are high-impact; confirm with LLM when available.
    return rule_route.operation in {"visualize", "compare", "analyze"}


def _merge_routes(rule_route: TaskRoute, llm_route: TaskRoute) -> TaskRoute:
    if llm_route.confidence >= rule_route.confidence + 0.05:
        return llm_route.model_copy(
            update={
                "needs_chart": llm_route.needs_chart
                or llm_route.operation == "visualize"
                or rule_route.needs_chart,
                "needs_calculation": llm_route.needs_calculation
                or llm_route.operation
                in {"calculate", "visualize", "compare", "analyze"}
                or rule_route.needs_calculation,
                "reason": (
                    f"{llm_route.reason} (merged with rule={rule_route.operation})"
                ),
            }
        )
    if (
        rule_route.operation == "visualize"
        or rule_route.needs_chart
        or llm_route.operation == "visualize"
        or llm_route.needs_chart
    ):
        base = (
            rule_route
            if rule_route.operation == "visualize" or rule_route.needs_chart
            else llm_route
        )
        return base.model_copy(
            update={
                "operation": "visualize",
                "needs_chart": True,
                "needs_calculation": True,
                "confidence": max(rule_route.confidence, llm_route.confidence, 0.85),
                "reason": (
                    f"{base.reason} Visualization requirement preserved across routers."
                ),
            }
        )
    return rule_route.model_copy(
        update={
            "needs_chart": rule_route.needs_chart or llm_route.needs_chart,
            "needs_calculation": (
                rule_route.needs_calculation or llm_route.needs_calculation
            ),
        }
    )
