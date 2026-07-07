from tabrec_agent.schemas import QuerySpec
from tabrec_agent.state import AgentState


def understand_query(state: AgentState) -> dict:
    # TODO: Replace this mock with LLM-based query understanding.
    return {
        "query_spec": QuerySpec(
            metric="revenue",
            operation="year_over_year_growth",
            target_period="2024",
            baseline_period="2023",
            output_format="percent",
        )
    }
