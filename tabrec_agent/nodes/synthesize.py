from __future__ import annotations

import json
from typing import Any

from tabrec_agent.schemas import AgentError, FinalAnswer
from tabrec_agent.state import AgentState


def synthesize(state: AgentState) -> dict:
    """Turn deterministic execution details into a direct user-facing answer."""

    if not state.get("retrieval_hits"):
        return {
            "final_answer": FinalAnswer(
                answer="没有在当前 Excel 知识库中找到足够相关的表格。请补充业务对象、指标或时间范围。",
                confidence=0.0,
                warnings=["no_retrieval_hit"],
            )
        }

    result = state.get("compute_result")
    verification = state.get("verification")
    if result is None:
        return {
            "final_answer": FinalAnswer(
                answer="已经找到候选表格，但目前还没有取得足以回答问题的数据。",
                confidence=0.2,
                warnings=["missing_compute_result"],
            )
        }

    if result.error == "clarification_required":
        return {
            "final_answer": FinalAnswer(
                answer=str(result.value or "请补充更具体的表格范围或分析目标。"),
                confidence=0.35,
                citations=result.cited_cells,
                warnings=["clarification_required"],
            )
        }

    deterministic_answer = _deterministic_answer(state)
    answer = deterministic_answer
    errors = state.get("errors", [])
    config = state.get("config")
    is_mock = state["input"].index_name.startswith("mock")

    use_deterministic_total = _has_deterministic_numeric_total(state)
    if (
        config
        and config.enable_llm_synthesis
        and not is_mock
        and not use_deterministic_total
    ):
        try:
            answer = _llm_answer(state, deterministic_answer)
        except Exception as error:  # noqa: BLE001
            errors = [
                *errors,
                AgentError(
                    node="answer_synthesizer",
                    message=str(error),
                    detail={"fallback": "deterministic_answer"},
                ),
            ]

    warnings = []
    confidence = 0.9
    if verification is not None and not verification.passed:
        warnings.append(verification.reason)
        confidence = 0.45

    return {
        "final_answer": FinalAnswer(
            answer=answer,
            confidence=confidence,
            citations=result.cited_cells,
            warnings=warnings,
        ),
        "errors": errors,
    }


def _deterministic_answer(state: AgentState) -> str:
    result = state["compute_result"]
    spec = state.get("query_spec")
    operation = spec.operation if spec else "lookup"
    observation = _latest_execution_observation(state)
    data = observation.data if observation else {}

    if operation == "lookup":
        rows = (
            data.get("answer_rows")
            or data.get("rows")
            or data.get("result_rows")
            or []
        )
        answer_columns = data.get("answer_columns") or (
            spec.answer_columns if spec else []
        )
        if not answer_columns:
            value_column = data.get("value_column") or (
                spec.value_column if spec else None
            )
            answer_columns = [value_column] if value_column else []
        if data.get("combine_mode") == "union" and answer_columns and rows:
            provenance = [
                column
                for column in ("来源工作簿", "来源工作表")
                if any(row.get(column) not in (None, "") for row in rows)
            ]
            projected = [
                {
                    column: row.get(column)
                    for column in [*answer_columns, *provenance]
                    if row.get(column) not in (None, "")
                }
                for row in rows
            ]
            projected = [row for row in projected if row]
            if projected:
                return _rows_answer(
                    projected,
                    spec.answer_instruction if spec else "",
                )
        if len(answer_columns) == 1 and rows:
            value_column = answer_columns[0]
            raw_values = [
                row.get(value_column)
                for row in rows
                if row.get(value_column) not in (None, "")
            ]
            numeric_values = [_as_number(value) for value in raw_values]
            if (
                len(raw_values) > 1
                and all(value is not None for value in numeric_values)
                and _question_requests_numeric_total(state["input"].user_query)
            ):
                total = sum(value for value in numeric_values if value is not None)
                listed = "、".join(str(value) for value in raw_values)
                return f"{value_column}分别为{listed}，合计{_format_number(total)}。"
            values = raw_values
            values = list(dict.fromkeys(str(value) for value in values))
            if len(values) == 1:
                return f"{value_column}：{values[0]}"
            if values:
                return f"{value_column}包括：" + "、".join(values)
        if answer_columns and rows:
            projected = [
                {
                    column: row.get(column)
                    for column in answer_columns
                    if row.get(column) not in (None, "")
                }
                for row in rows
            ]
            projected = [row for row in projected if row]
            if projected:
                return _rows_answer(
                    projected,
                    spec.answer_instruction if spec else "",
                )
        return str(result.value or "没有找到符合条件的记录。")

    if operation == "visualize":
        title = data.get("title") or (spec.chart_title if spec else None)
        x_label = data.get("x_axis_label") or data.get("x_column")
        y_label = data.get("y_axis_label") or data.get("y_column")
        count = len(data.get("rows") or [])
        if title:
            return (
                f"已生成“{title}”图表，共 {count} 个数据点。"
                f"横轴为{x_label}，纵轴为{y_label}。"
            )
        return str(result.value or "已生成图表。")

    if operation in {"calculate", "compare"}:
        rows = data.get("result_rows") or []
        if rows:
            return _rows_answer(rows, spec.answer_instruction if spec else "")
        metric = (
            spec.value_column or spec.y_column or spec.metric
            if spec
            else "目标指标"
        )
        return f"{metric}的计算结果为{_format_value(result.value, result.unit)}。"

    if operation == "summarize":
        return str(result.value or "已完成表格摘要。")
    if operation == "analyze":
        if data.get("method") == "type_aware_relationship_analysis":
            conclusions = [
                str(item.get("conclusion"))
                for item in data.get("analyses", [])
                if item.get("conclusion")
            ]
            if conclusions:
                return "\n".join(f"- {item}" for item in conclusions)
        return str(result.value or "已完成表格分析。")
    return str(result.value or "已完成分析。")


def _rows_answer(rows: list[dict[str, Any]], instruction: str) -> str:
    if len(rows) == 1:
        content = "，".join(f"{key}：{value}" for key, value in rows[0].items())
        return content + "。"
    heading = instruction.strip() or f"共得到 {len(rows)} 条结果"
    lines = [heading + "："]
    for index, row in enumerate(rows[:20], start=1):
        content = "，".join(f"{key}：{value}" for key, value in row.items())
        lines.append(f"{index}. {content}")
    return "\n".join(lines)


def _llm_answer(state: AgentState, deterministic_answer: str) -> str:
    from tabrec_agent.integrations.qwen_planner import (
        chat_with_qwen,
        planner_available,
    )

    config = state["config"]
    if not planner_available(config):
        return deterministic_answer

    observation = _latest_execution_observation(state)
    payload = {
        "question": state["input"].contextual_query(),
        "query_spec": state["query_spec"].model_dump()
        if state.get("query_spec")
        else None,
        "deterministic_answer": deterministic_answer,
        "execution": _truncate_payload(
            _execution_view(observation.data if observation else {})
        ),
        "citations": [
            item.model_dump()
            for item in state["compute_result"].cited_cells[:20]
        ],
        "review_feedback": state.get("repair_feedback", ""),
    }
    prompt = """The spreadsheet backend already executed a deterministic plan.
Answer the user's question directly using ONLY the execution payload.

Rules:
1. Do not invent values or columns.
2. Start with the actual answer, not process narration such as "found N rows".
3. Preserve requested ranking, conditions and number of results.
4. For charts, state what the chart shows and the actual x/y semantics.
5. If the evidence conflicts with the question premise, point out the conflict.
6. Return concise Chinese Markdown, with no JSON and no implementation metadata.
7. For statistical analysis, report the method, statistic or correlation,
   p-value when available, conclusion, assumptions and sample-size warnings.
8. For open table analysis, explain business purpose and key findings instead
   of merely listing row counts, column names or sample rows.
9. For cross-worksheet results, preserve the source worksheet for every answer.

Payload:
""" + json.dumps(payload, ensure_ascii=False, default=str, indent=2)
    text = chat_with_qwen(
        [
            {
                "role": "system",
                "content": "You produce concise evidence-grounded spreadsheet answers.",
            },
            {"role": "user", "content": prompt},
        ],
        config,
        purpose="answer_synthesis",
    ).strip()
    return _normalize_markdown_answer(text) or deterministic_answer


def _normalize_markdown_answer(text: str) -> str:
    """Convert escaped line separators occasionally emitted by chat models."""

    return text.replace("\\r\\n", "\n").replace("\\n", "\n")


def _question_requests_numeric_total(query: str) -> bool:
    normalized = query.lower()
    return any(
        token in normalized
        for token in ("quantity", "amount", "total", "数量", "金额", "总计", "合计")
    )


def _has_deterministic_numeric_total(state: AgentState) -> bool:
    spec = state.get("query_spec")
    if not spec or spec.operation != "lookup":
        return False
    if not _question_requests_numeric_total(state["input"].user_query):
        return False
    observation = _latest_execution_observation(state)
    rows = observation.data.get("answer_rows", []) if observation else []
    columns = observation.data.get("answer_columns", []) if observation else []
    if len(columns) != 1 or len(rows) <= 1:
        return False
    return all(_as_number(row.get(columns[0])) is not None for row in rows)


def _as_number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _latest_execution_observation(state: AgentState) -> Any | None:
    execution_tools = {
        "execute_table_plan",
        "run_calculation",
        "run_pandas_sandbox",
        "generate_chart",
        "analyze_relationship",
        "build_summary_evidence",
    }
    return next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name in execution_tools and item.success
        ),
        None,
    )


def _truncate_payload(value: Any, limit: int = 7000) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return value
    return {"truncated": True, "preview": text[:limit]}


def _execution_view(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    view = dict(data)
    full_rows = view.get("matched_rows_full")
    if isinstance(full_rows, list) and len(full_rows) > 12:
        view["matched_rows_full"] = full_rows[:12]
        view["matched_rows_full_truncated"] = len(full_rows) - 12
    return view


def _format_value(value: float | str | None, unit: str | None) -> str:
    if isinstance(value, float) and unit == "percent":
        return f"{value:.2%}"
    if value is None:
        return "空结果"
    return str(value)
