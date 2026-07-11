from tabrec_agent.schemas import FinalAnswer
from tabrec_agent.state import AgentState


def synthesize(state: AgentState) -> dict:
    # TODO(B/C): Replace template output with final answer generation if needed.
    if not state.get("retrieval_hits"):
        return {
            "final_answer": FinalAnswer(
                answer="没有在当前 Excel 表格索引中找到足够相关的表格，请换一种问法或补充数据范围。",
                confidence=0.0,
                warnings=["no_retrieval_hit"],
            )
        }

    result = state.get("compute_result")
    verification = state.get("verification")

    if result is None:
        return {
            "final_answer": FinalAnswer(
                answer="已召回相关表格，但计算 Agent 没有返回结果。",
                confidence=0.2,
                warnings=["missing_compute_result"],
            )
        }

    warnings = []
    confidence = 0.9
    if verification is not None and not verification.passed:
        warnings.append(verification.reason)
        confidence = 0.45

    return {
        "final_answer": FinalAnswer(
            answer="Mock answer: 2024 revenue increased by 30% compared with 2023.",
            confidence=confidence,
            citations=result.cited_cells,
            warnings=warnings,
        )
    }
