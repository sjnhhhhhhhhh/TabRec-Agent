from __future__ import annotations

from pathlib import Path
from typing import Any

from tabrec_agent.schemas import ComputeResult, FinalAnswer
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
        baseline = state.get("repair_baseline_answer")
        if baseline is not None:
            # A repair attempt wiped the execution artifacts and could not rebuild
            # them. The pre-repair answer is imperfect but grounded, so it still
            # beats telling the user nothing was found.
            return {
                "final_answer": baseline.model_copy(
                    update={
                        "confidence": min(baseline.confidence, 0.5),
                        "warnings": [
                            *baseline.warnings,
                            "输出修复未能重建结果，已保留修复前的答案。",
                        ],
                    }
                )
            }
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

    if not result.success:
        # _deterministic_answer describes a result; there is none. Its fallback is
        # `str(result.value or "已完成分析。")`, and a failed run has no value, so
        # letting it through would report success for a run that produced nothing.
        return {
            "final_answer": FinalAnswer(
                answer=_failure_answer(state, result),
                confidence=0.0,
                citations=result.cited_cells,
                warnings=[
                    reason
                    for reason in (
                        result.error,
                        verification.reason if verification else None,
                    )
                    if reason
                ],
            ),
            "errors": state.get("errors", []),
        }

    deterministic_answer = _deterministic_answer(state)
    warnings = []
    confidence = 0.9
    if verification is not None and not verification.passed:
        warnings.append(verification.reason)
        confidence = 0.45

    return {
        "final_answer": FinalAnswer(
            answer=deterministic_answer,
            confidence=confidence,
            citations=result.cited_cells,
            warnings=warnings,
        ),
        "errors": state.get("errors", []),
    }


def _failure_answer(state: AgentState, result: ComputeResult) -> str:
    """Say what was tried and what the user can do, naming the tables we used.

    The dominant cause is retrieval landing on the wrong sheet, and the user is
    the only one who can tell. Listing the tables we actually worked on is what
    makes that diagnosable from the answer alone.
    """

    lines = ["没能在选定的表格上得出可靠结论。"]

    tables = state.get("retrieved_tables") or []
    hit_ids = {hit.table_id for hit in (state.get("retrieval_hits") or [])}
    used = [table for table in tables if table.table_id in hit_ids] or tables
    if used:
        lines.append("")
        lines.append("本次使用的数据来源：")
        lines.extend(
            f"- {Path(table.workbook_id).name} / {table.sheet_name}"
            for table in used[:5]
        )

    plan = state.get("task_plan")
    done = [
        step for step in getattr(plan, "steps", []) or [] if step.status == "completed"
    ]
    if done:
        lines.append("")
        lines.append("已完成的步骤：")
        # The observation is what was actually found, which is more use for
        # spotting a wrong table than the step's own description.
        lines.extend(
            f"- {step.description}——{step.observation}"
            if step.observation
            else f"- {step.description}"
            for step in done[:5]
        )

    blocked = next(
        (
            step
            for step in getattr(plan, "steps", []) or []
            if step.status == "blocked" and step.observation
        ),
        None,
    )
    if blocked is not None:
        lines.append("")
        lines.append(f"卡在这一步：{blocked.description}——{blocked.observation}")

    lines.append("")
    lines.append(
        "如果上面的数据来源不是你想问的表，请在问题里点明工作簿或工作表名称；"
        "如果来源正确，请补充具体的字段、口径或时间范围后重试。"
    )
    return "\n".join(lines)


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
            relationship_answer = _relationship_analysis_answer(data)
            if relationship_answer:
                return relationship_answer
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


def _has_deterministic_relationship_analysis(state: AgentState) -> bool:
    spec = state.get("query_spec")
    if not spec or spec.operation != "analyze":
        return False
    observation = _latest_execution_observation(state)
    if not observation:
        return False
    data = observation.data
    return (
        data.get("method") == "type_aware_relationship_analysis"
        and bool(data.get("analyses"))
    )


def _relationship_analysis_answer(data: dict[str, Any]) -> str:
    analyses = [
        item
        for item in data.get("analyses", [])
        if isinstance(item, dict)
    ]
    if not analyses:
        return ""

    sections = [
        section
        for item in analyses
        if (section := _relationship_result_section(item))
    ]
    warnings = [str(item) for item in data.get("warnings", []) if item]
    if warnings:
        cleaned = [item.rstrip("。；; ") for item in dict.fromkeys(warnings)]
        sections.append("**数据限制：** " + "；".join(cleaned) + "。")
    return "\n\n".join(sections)


def _relationship_result_section(analysis: dict[str, Any]) -> str:
    columns = [str(item) for item in analysis.get("columns", [])]
    left = columns[0] if columns else "字段一"
    right = columns[1] if len(columns) > 1 else "字段二"
    method = analysis.get("method")
    status = analysis.get("status")
    if status != "completed":
        conclusion = str(analysis.get("conclusion") or "当前数据不足以完成分析。")
        return f"**结论：** {left}与{right}暂时无法可靠判断关系。\n\n{conclusion}"

    if method == "correlation":
        pearson = _as_number(analysis.get("pearson_r"))
        p_value = _as_number(analysis.get("pearson_p_value"))
        spearman = _as_number(analysis.get("spearman_rho"))
        sample_size = analysis.get("sample_size")
        if pearson is None:
            return str(analysis.get("conclusion") or "")

        direction = "正" if pearson > 0 else "负" if pearson < 0 else ""
        strength = _correlation_strength(abs(pearson))
        trend = (
            f"{left}较大时，{right}通常也较高"
            if pearson > 0
            else f"{left}较大时，{right}通常较低"
            if pearson < 0
            else f"{left}的变化与{right}没有明显的线性同向或反向趋势"
        )
        conclusion = (
            f"**结论：** 在当前样本中，**{left}**与**{right}**呈"
            f"**{strength}{direction}相关**。也就是说，{trend}；"
            "但这是总体趋势，并非每条记录都必然如此。"
        )
        evidence = [
            f"Pearson 相关系数 r = {_format_statistic(pearson)}，"
            f"数值越接近 {'1' if pearson >= 0 else '-1'}，"
            f"表示两者的{direction or ''}线性关系越明显"
        ]
        if p_value is not None:
            alpha = _as_number(analysis.get("significance_level"))
            if alpha is None:
                alpha = 0.05
            significance = (
                "达到统计显著"
                if p_value < alpha
                else "未达到统计显著"
            )
            evidence.append(
                f"p = {_format_statistic(p_value)}，"
                f"以 {alpha:g} 为阈值，{significance}"
            )
        if spearman is not None:
            evidence.append(
                f"Spearman 等级相关系数 rho = {_format_statistic(spearman)}，"
                "用于辅助判断整体排序趋势"
            )
        if sample_size is not None:
            evidence.append(f"有效配对样本量 n = {sample_size}")
        evidence_text = "**统计依据：**\n" + "\n".join(
            f"- {item}；" for item in evidence
        )
        limits = (
            "**解释边界：** 相关性说明两项指标在当前数据中共同变化，"
            "但不能单凭相关系数证明因果关系；个别项目仍可能偏离总体趋势，"
            "其他项目特征也可能同时影响结果。"
        )
        return "\n\n".join((conclusion, evidence_text, limits))

    if method == "chi_square":
        p_value = _as_number(analysis.get("p_value"))
        statistic = _as_number(analysis.get("chi_square"))
        cramers_v = _as_number(analysis.get("cramers_v"))
        sample_size = analysis.get("sample_size")
        evidence = []
        if statistic is not None:
            evidence.append(f"卡方统计量 = {_format_statistic(statistic)}")
        if p_value is not None:
            evidence.append(f"p = {_format_statistic(p_value)}")
        if cramers_v is not None:
            evidence.append(f"Cramer's V = {_format_statistic(cramers_v)}")
        if sample_size is not None:
            evidence.append(f"样本量 n = {sample_size}")
        return (
            f"**结论：** {analysis.get('conclusion')}\n\n"
            "**统计依据：** " + "；".join(evidence) + "。\n\n"
            "**解释边界：** 卡方检验反映类别之间是否有关联，不能直接证明因果关系。"
        )

    if method == "kruskal_wallis":
        statistic = _as_number(analysis.get("statistic"))
        p_value = _as_number(analysis.get("p_value"))
        sample_size = analysis.get("sample_size")
        evidence = []
        if statistic is not None:
            evidence.append(f"Kruskal-Wallis H = {_format_statistic(statistic)}")
        if p_value is not None:
            evidence.append(f"p = {_format_statistic(p_value)}")
        if sample_size is not None:
            evidence.append(f"样本量 n = {sample_size}")
        return (
            f"**结论：** {analysis.get('conclusion')}\n\n"
            "**统计依据：** " + "；".join(evidence) + "。\n\n"
            "**解释边界：** 该检验说明不同组的分布是否存在差异，"
            "仍需结合各组统计值判断差异方向。"
        )

    return str(analysis.get("conclusion") or "")


def _correlation_strength(value: float) -> str:
    if value >= 0.8:
        return "强"
    if value >= 0.5:
        return "中等"
    if value >= 0.3:
        return "弱"
    return "很弱"


def _format_statistic(value: float) -> str:
    absolute = abs(value)
    if absolute and absolute < 0.0001:
        return f"{value:.2e}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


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


def _format_value(value: float | str | None, unit: str | None) -> str:
    if isinstance(value, float) and unit == "percent":
        return f"{value:.2%}"
    if value is None:
        return "空结果"
    return str(value)
