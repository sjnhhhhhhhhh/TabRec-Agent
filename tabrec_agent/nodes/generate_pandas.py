from tabrec_agent.schemas import PandasCode
from tabrec_agent.state import AgentState


def generate_pandas(state: AgentState) -> dict:
    # TODO: Replace this mock with code generation based on TableIR + QuerySpec.
    table_id = state["tables"][0].table_id
    return {
        "pandas_code": PandasCode(
            target_table_ids=[table_id],
            code="# TODO: generate executable pandas code here",
            explanation="mock code plan for year-over-year revenue growth",
        )
    }
