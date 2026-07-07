from langgraph.graph import END, START, StateGraph

from .nodes import (
    detect_tables,
    exec_sandbox,
    extract_table,
    generate_pandas,
    synthesize,
    understand_query,
    verify,
)
from .state import AgentState


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("detect_tables", detect_tables)
    graph.add_node("extract_table", extract_table)
    graph.add_node("understand_query", understand_query)
    graph.add_node("generate_pandas", generate_pandas)
    graph.add_node("exec_sandbox", exec_sandbox)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "detect_tables")
    graph.add_edge("detect_tables", "extract_table")
    graph.add_edge("extract_table", "understand_query")
    graph.add_edge("understand_query", "generate_pandas")
    graph.add_edge("generate_pandas", "exec_sandbox")
    graph.add_edge("exec_sandbox", "verify")
    graph.add_edge("verify", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
