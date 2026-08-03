from tabrec_agent.schemas import (
    AgentTraceStep,
    CellCitation,
    ComputeAgentRequest,
    ComputeResult,
    QuerySpec,
)
from tabrec_agent.state import AgentState


def call_compute_agent(state: AgentState) -> dict:
    # TODO(C): Replace this mock with the ReAct compute subagent.
    table = state["retrieved_tables"][0]
    config = state["config"]
    request = ComputeAgentRequest(
        user_query=state["input"].user_query,
        rag_context=state["rag_context"],
        tables=state["retrieved_tables"],
        max_steps=config.compute_max_steps,
    )

    return {
        "compute_agent_request": request,
        "query_spec": QuerySpec(
            metric="revenue",
            operation="year_over_year_growth",
            target_period="2024",
            baseline_period="2023",
            output_format="percent",
            target_table_ids=[table.table_id],
        ),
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
            trace=[
                AgentTraceStep(
                    step=1,
                    thought="Mock ReAct step: inspect schema and calculate growth.",
                    action="run_pandas",
                    observation="result = 0.3",
                )
            ],
        ),
    }
