from tabrec_agent.schemas import TableRegion
from tabrec_agent.state import AgentState


def detect_tables(state: AgentState) -> dict:
    # TODO: Replace this mock with PDF/image table detection.
    return {
        "table_regions": [
            TableRegion(
                table_id="table_1",
                page=1,
                bbox=[120.0, 300.0, 860.0, 620.0],
                confidence=0.9,
            )
        ]
    }
