from tabrec_agent.schemas import VerificationResult
from tabrec_agent.state import AgentState


def verify(state: AgentState) -> dict:
    # TODO: Replace this mock with result quality checks and retry routing.
    return {
        "verification": VerificationResult(
            passed=True,
            reason="mock verification passed",
            retry_target="none",
        )
    }
