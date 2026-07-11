from tabrec_agent.schemas import VerificationResult
from tabrec_agent.state import AgentState


def verify(state: AgentState) -> dict:
    # TODO(B/C): Add real checks for execution errors, abnormal values, and citations.
    result = state.get("compute_result")
    if result is None:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="No compute result returned by compute agent.",
                retry_target="call_compute_agent",
            )
        }

    if not result.success:
        return {
            "verification": VerificationResult(
                passed=False,
                reason=result.error or "Compute agent failed.",
                retry_target="call_compute_agent",
            )
        }

    if not result.cited_cells:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="Compute result has no cited source cells.",
                retry_target="call_compute_agent",
            )
        }

    return {
        "verification": VerificationResult(
            passed=True,
            reason="Mock verification passed.",
            retry_target="none",
        )
    }
