from __future__ import annotations

import json
import re
from typing import Any

from tabrec_agent.schemas import AgentError
from tabrec_agent.state import AgentState

from .synthesize import _latest_execution_observation


def answer_agent(state: AgentState) -> dict:
    """Use the main graph's complete state to write the user-facing answer."""

    final = state.get("final_answer")
    result = state.get("compute_result")
    config = state.get("config")
    if (
        final is None
        or result is None
        or result.error == "clarification_required"
        or not state.get("retrieval_hits")
        or not config
        or not config.enable_llm_synthesis
        or state["input"].index_name.startswith("mock")
    ):
        return {}

    errors = state.get("errors", [])
    try:
        answer = _write_answer(state, final.answer)
    except Exception as error:  # noqa: BLE001
        return {
            "errors": [
                *errors,
                AgentError(
                    node="answer_agent",
                    message=str(error),
                    detail={"fallback": "grounded_draft"},
                ),
            ]
        }

    if not answer:
        return {}
    return {
        "final_answer": final.model_copy(update={"answer": answer}),
        "errors": errors,
    }


def _write_answer(state: AgentState, grounded_draft: str) -> str:
    from tabrec_agent.integrations.qwen_planner import (
        chat_with_qwen,
        planner_available,
    )

    config = state["config"]
    if not planner_available(config):
        return grounded_draft

    observation = _latest_execution_observation(state)
    table = _selected_table(state)
    payload = {
        "question_and_conversation": state["input"].contextual_query(),
        "task_route": _dump(state.get("task_route")),
        "query_spec": _dump(state.get("query_spec")),
        "selected_table": table,
        "grounded_draft": grounded_draft,
        "execution_result": _truncate_payload(
            _execution_view(observation.data if observation else {}),
            limit=12000,
        ),
        "semantic_derivation": _semantic_derivation_summary(state),
        "tool_trace": _tool_trace(state),
        "citations": [
            item.model_dump()
            for item in state["compute_result"].cited_cells[:30]
        ],
        "verification": _dump(state.get("verification")),
        "review_feedback": state.get("repair_feedback", ""),
        "task_specific_contract": _task_specific_contract(state),
    }
    prompt = """You are the mandatory final Answer Agent in an Excel analysis system.
The planner and tools have already completed the task. Your only job is to turn
their verified state into a useful, natural answer to the user's current question.

The grounded_draft is a factual contract, not a style template. Preserve every
material value, unit, condition, ranking and limitation in it. You may reorganize
and explain those facts, but must not change them or invent unsupported facts.

Answer policy:
1. Answer the current question immediately. Do not narrate retrieval or execution.
2. Obey task_specific_contract as a hard output boundary. It overrides any
   stylistic tendency to add examples, causes or background knowledge.
3. Adapt detail to the task instead of always using the same template:
   - lookup: give the requested value and enough context to identify it;
   - calculate/compare: give the result, operands or formula, and interpretation;
   - visualize: explain what the generated chart represents and its key supported
     observation, without pretending a chart was generated when it was not;
   - analyze: explain the conclusion, evidence, practical meaning and limitations.
4. For relationship analysis, explicitly answer the user's directional question
   (for example, "usually yes, but not necessarily for every row"). Explain the
   coefficient in plain language, report p-value and sample size when supplied,
   and distinguish correlation from causation.
5. Never add a named entity, row example, causal factor or domain explanation
   from model memory. A concrete example is allowed only when its identity and
   all cited values appear together in execution_result. Otherwise discuss only
   the observed statistical pattern and say that unobserved factors may exist.
6. If evidence conflicts with the user's premise, correct the premise politely.
7. Do not expose implementation terms such as payload, planner, tool or state.
8. Return Chinese Markdown. Prefer 2-4 short paragraphs or a compact bullet list
   for analysis tasks; do not compress a complete analysis into one sentence.
9. Do not append execution metadata, citations IDs, or a generic offer to help.
10. Treat landmark_knowledge as a model-assisted inference, never as an
    authoritative or source-explicit fact. When source rows were deduplicated,
    state both the original row count and unique-entity count.

State payload:
""" + json.dumps(payload, ensure_ascii=False, default=str, indent=2)
    text = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "You are an evidence-grounded Excel answer writer. "
                    "Be clear, explanatory and faithful to verified results."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        config,
        purpose="answer_agent",
    ).strip()
    normalized = _normalize_markdown_answer(text) or grounded_draft
    return _align_count_chart_totals(state, normalized)


def _selected_table(state: AgentState) -> dict[str, Any] | None:
    tables = state.get("retrieved_tables", [])
    if not tables:
        return None
    observation = _latest_execution_observation(state)
    table_index = observation.data.get("table_index", 0) if observation else 0
    try:
        table = tables[int(table_index)]
    except (IndexError, TypeError, ValueError):
        table = tables[0]
    return {
        "workbook": table.workbook_id,
        "sheet": table.sheet_name,
        "title": table.title,
        "columns": table.columns,
        "row_count": len(table.rows),
    }


def _tool_trace(state: AgentState) -> list[dict[str, Any]]:
    trace = []
    for item in state.get("tool_observations", [])[-8:]:
        trace.append(
            {
                "tool": item.tool_name,
                "success": item.success,
                "summary": item.message,
            }
        )
    return trace


def _semantic_derivation_summary(state: AgentState) -> dict[str, Any]:
    observation = next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name == "derive_dimension" and item.success
        ),
        None,
    )
    if observation is None:
        return {}
    rows = observation.data.get("rows") or []
    basis_counts: dict[str, int] = {}
    for row in rows:
        basis = str(row.get("派生依据") or row.get("映射依据") or "unknown")
        basis_counts[basis] = basis_counts.get(basis, 0) + 1
    return {
        "target_dimension": observation.data.get("target_dimension"),
        "coverage": observation.data.get("coverage"),
        "source_rows": len(rows),
        "basis_counts": basis_counts,
        "unresolved_values": observation.data.get("unresolved_values") or [],
    }


def _task_specific_contract(state: AgentState) -> str:
    spec = state.get("query_spec")
    if spec and spec.operation == "analyze" and spec.analysis_type == "relationship":
        return (
            "Write exactly three compact parts: (1) direct directional conclusion, "
            "(2) statistical evidence and its plain-language meaning, and "
            "(3) sample/causality limitations. The user did not request examples: "
            "do not mention any building, company, person, place or concrete row, "
            "even if known from model memory. Do not list hypothetical causal "
            "factors. Do not add any fact absent from grounded_draft and "
            "execution_result."
        )
    return (
        "Answer the requested task directly. Add detail only when supported by "
        "grounded_draft or execution_result."
    )


def _align_count_chart_totals(state: AgentState, answer: str) -> str:
    """Keep user-facing entity totals consistent with grouped chart rows."""

    chart = next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name == "generate_chart"
            and item.success
            and item.data.get("aggregation") == "count"
        ),
        None,
    )
    if chart is None:
        return answer
    y_column = str(chart.data.get("y_column") or "")
    rows = chart.data.get("rows") or []
    values = [row.get(y_column) for row in rows if isinstance(row, dict)]
    if not values or any(
        not isinstance(value, (int, float)) or isinstance(value, bool)
        for value in values
    ):
        return answer
    total = float(sum(values))
    rendered_total = str(int(total)) if total.is_integer() else f"{total:g}"
    pattern = re.compile(
        r"(?P<prefix>共(?:计)?(?:覆盖)?|合计|总计|覆盖)"
        r"(?P<space>\s*\*{0,2})(?P<number>\d+(?:\.\d+)?)"
        r"(?P<suffix>\s*\*{0,2}\s*(?:栋|个|条|项|家))",
        re.I,
    )

    def replace(match: re.Match[str]) -> str:
        if abs(float(match.group("number")) - total) <= 1e-9:
            return match.group(0)
        return (
            match.group("prefix")
            + match.group("space")
            + rendered_total
            + match.group("suffix")
        )

    return pattern.sub(replace, answer)


def _dump(value: Any) -> Any:
    return value.model_dump() if hasattr(value, "model_dump") else value


def _truncate_payload(value: Any, *, limit: int) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return value
    return {"truncated": True, "preview": text[:limit]}


def _execution_view(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    view = dict(data)
    if view.get("evidence_source") == "source_preview":
        # These rows are the top of the table, not rows the analysis selected.
        # Passing them as evidence invites the model to cite unrelated rows.
        view.pop("evidence_rows", None)
        view["evidence_note"] = (
            "本次执行没有产生可追溯的证据行，下方数据仅为表格预览，不能作为答案依据。"
        )
    for key in ("matched_rows_full", "rows", "result_rows", "evidence_rows"):
        rows = view.get(key)
        if isinstance(rows, list) and len(rows) > 30:
            view[key] = rows[:30]
            view[f"{key}_truncated"] = len(rows) - 30
    return view


def _normalize_markdown_answer(text: str) -> str:
    return text.replace("\\r\\n", "\n").replace("\\n", "\n")
