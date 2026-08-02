import re

from tabrec_agent.schemas import TaskRoute
from tabrec_agent.state import AgentState


def route_intent(state: AgentState) -> dict:
    query = state["input"].user_query.lower()

    visualize_terms = ("图", "chart", "plot", "visual", "柱状", "折线", "饼图", "雷达")
    calculate_terms = (
        "计算",
        "统计",
        "总和",
        "平均",
        "最高",
        "最低",
        "多少个",
        "数量",
        "个数",
        "sum",
        "average",
        "max",
        "min",
        "growth",
        "count",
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
        re.search(r"比.{1,30}(?:高|低|多|少|增加|减少)", query)
        and ("百分之" in query or "%" in query or "多少" in query)
    )

    if any(term in query for term in visualize_terms):
        route = TaskRoute(
            operation="visualize",
            confidence=0.85,
            reason="Query asks for a chart or visualization.",
            needs_chart=True,
            needs_calculation=True,
        )
    elif relative_comparison or any(term in query for term in compare_terms):
        route = TaskRoute(
            operation="compare",
            confidence=0.78,
            reason="Query asks for a comparison.",
            needs_calculation=True,
        )
    elif any(term in query for term in analyze_terms) or any(
        phrase in query for phrase in analyze_phrases
    ):
        route = TaskRoute(
            operation="analyze",
            confidence=0.78,
            reason="Query asks for relationship analysis or evidence-based interpretation.",
            needs_calculation=True,
        )
    elif any(term in query for term in calculate_terms):
        route = TaskRoute(
            operation="calculate",
            confidence=0.76,
            reason="Query asks for numeric analysis.",
            needs_calculation=True,
        )
    elif any(term in query for term in summarize_terms):
        route = TaskRoute(
            operation="analyze",
            confidence=0.72,
            reason="Query asks for evidence-based table summarization.",
        )
    else:
        route = TaskRoute(
            operation="lookup",
            confidence=0.6,
            reason="Default to table lookup.",
        )

    return {
        "task_route": route,
        "route_history": [*state.get("route_history", []), f"route_intent:{route.operation}"],
    }
