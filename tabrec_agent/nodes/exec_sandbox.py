from tabrec_agent.schemas import CellCitation, ComputeResult
from tabrec_agent.state import AgentState


def exec_sandbox(state: AgentState) -> dict:
    # TODO: Replace this mock with isolated pandas execution.
    table = state["tables"][0]
    return {
        "compute_result": ComputeResult(
            value=0.3,
            unit="percent",
            intermediate_steps=[
                "mock: 2024 revenue = 130",
                "mock: 2023 revenue = 100",
                "mock: (130 - 100) / 100 = 0.3",
            ],
            cited_cells=[
                CellCitation(table_id=table.table_id, row=1, column="revenue", value=130),
                CellCitation(table_id=table.table_id, row=0, column="revenue", value=100),
            ],
            success=True,
        )
    }
