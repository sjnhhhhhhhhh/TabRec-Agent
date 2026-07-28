from tabrec_agent.schemas import VerificationResult
from tabrec_agent.state import AgentState


def verify(state: AgentState) -> dict:
    # TODO(B/C): Add real checks for execution errors, abnormal values, and citations.
    result = state.get("compute_result")
    if result is None:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="Exploration ended without an executable result.",
                retry_target="react_loop",
            )
        }

    if not result.success:
        if result.error == "clarification_required":
            return {
                "verification": VerificationResult(
                    passed=True,
                    reason="Agent decided to ask the user for clarification.",
                    retry_target="none",
                )
            }
        return {
            "verification": VerificationResult(
                passed=False,
                reason=result.error or "Compute agent failed.",
                retry_target="react_loop",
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
