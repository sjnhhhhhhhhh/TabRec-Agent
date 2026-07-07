from tabrec_agent.schemas import TableIR
from tabrec_agent.state import AgentState


def extract_table(state: AgentState) -> dict:
    # TODO: Replace this mock with multimodal table extraction.
    region = state["table_regions"][0]
    return {
        "tables": [
            TableIR(
                table_id=region.table_id,
                title="mock table",
                columns=["year", "revenue"],
                rows=[
                    {"year": "2023", "revenue": 100},
                    {"year": "2024", "revenue": 130},
                ],
                source_region=region,
                confidence=0.9,
            )
        ]
    }
