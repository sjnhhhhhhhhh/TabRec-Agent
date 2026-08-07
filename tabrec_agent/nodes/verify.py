from tabrec_agent.charting import chart_data_is_renderable
from tabrec_agent.nodes.output_review import evidence_issues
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

    spec = state.get("query_spec")
    route = state.get("task_route")
    visualization_required = bool(
        (spec is not None and spec.operation == "visualize")
        or (route is not None and route.needs_chart)
    )
    chart_ready = any(
        item.tool_name == "generate_chart"
        and item.success
        and chart_data_is_renderable(item.data)
        for item in state.get("tool_observations", [])
    )
    if visualization_required and not chart_ready:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="Visualization requested but no renderable chart artifact exists.",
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

    issues = evidence_issues(state)
    if issues:
        return {
            "verification": VerificationResult(
                passed=False,
                reason="；".join(issues),
                retry_target="react_loop",
            )
        }

    return {
        "verification": VerificationResult(
            passed=True,
            reason="Execution result and evidence checks passed.",
            retry_target="none",
        )
    }
