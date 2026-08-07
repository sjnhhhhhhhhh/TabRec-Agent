from __future__ import annotations

import json
import re
from typing import Any

from tabrec_agent.schemas import AgentError, ArtifactReview
from tabrec_agent.state import AgentState


def review_output(state: AgentState) -> dict:
    """Review answer, evidence and chart artifacts before they reach the user."""

    issues, repair_target = _rule_review(state)
    reviewer = "rules"
    errors = state.get("errors", [])
    config = state.get("config")
    is_mock = state["input"].index_name.startswith("mock")

    deterministic_result = (
        _is_deterministic_numeric_total(state)
        or _is_deterministic_period_comparison(state)
        or _is_deterministic_sandbox_chart(state)
    )
    if (
        not issues
        and config
        and config.enable_llm_review
        and not is_mock
        and not deterministic_result
    ):
        try:
            llm_review = _llm_review(state)
            if not llm_review.passed:
                issues = llm_review.issues or [llm_review.reason]
                repair_target = llm_review.repair_target
            reviewer = llm_review.reviewer
        except Exception as error:  # noqa: BLE001
            errors = [
                *errors,
                AgentError(
                    node="output_reviewer",
                    message=str(error),
                    detail={"fallback": "rule_review"},
                ),
            ]

    max_steps = config.output_review_max_steps if config else 2
    review_step = state.get("review_step", 0)
    late_entity_repair = bool(
        issues
        and review_step == max_steps
        and any(re.search(r"重复源记录|duplicate source", issue, re.I) for issue in issues)
    )
    reached_limit = review_step >= max_steps and not late_entity_repair
    if issues and reached_limit:
        final = state.get("final_answer")
        spec = state.get("query_spec")
        visual_failure = bool(spec and spec.operation == "visualize")
        if final is not None:
            answer = final.answer
            if visual_failure:
                answer = (
                    "当前无法可靠生成这张图表："
                    + "；".join(issues)
                    + "。请补充包含所需分组维度的表格字段后再试。"
                )
            final = final.model_copy(
                update={
                    "answer": answer,
                    "warnings": [
                        *final.warnings,
                        "输出审查达到修复上限：" + "；".join(issues),
                    ],
                    "confidence": min(final.confidence, 0.55),
                }
            )
        return {
            "artifact_review": ArtifactReview(
                passed=False,
                reason="Output review reached its bounded repair limit.",
                issues=issues,
                repair_target="none",
                reviewer=reviewer,
            ),
            "final_answer": final,
            "tool_observations": [
                item
                for item in state.get("tool_observations", [])
                if not (visual_failure and item.tool_name == "generate_chart")
            ],
            "errors": errors,
        }

    review = ArtifactReview(
        passed=not issues,
        reason="输出与证据检查通过。" if not issues else "；".join(issues),
        issues=issues,
        repair_target=repair_target if issues else "none",
        reviewer=reviewer,
    )
    return {"artifact_review": review, "errors": errors}


def prepare_output_repair(state: AgentState) -> dict:
    """Clear only execution artifacts so the planner can repair the failed output."""

    review = state["artifact_review"]
    spec = state.get("query_spec")
    preserve_visual_context = bool(spec and spec.operation == "visualize")
    preserved_observations = [
        item
        for item in state.get("tool_observations", [])
        if item.tool_name
        in {
            "inspect_table",
            "inspect_region",
            "search_cells",
            "profile_grid",
            "render_region",
            "visual_inspect",
            "profile_table",
            "derive_dimension",
        }
        or (
            preserve_visual_context
            and (
                (
                    item.tool_name
                    in {
                        "execute_table_plan",
                        "run_calculation",
                        "run_pandas_sandbox",
                    }
                    and item.success
                )
                or (item.tool_name == "generate_chart" and not item.success)
            )
        )
    ]
    return {
        "repair_feedback": review.reason,
        # Keep the answer this repair is trying to improve on. If the repair
        # attempt ends without an executable result, synthesize restores it
        # instead of degrading to "no data was obtained".
        "repair_baseline_answer": (
            state.get("repair_baseline_answer") or state.get("final_answer")
        ),
        "compute_result": None,
        "verification": None,
        "final_answer": None,
        "pending_action": None,
        "exploration_report": None,
        "explorer_observations": [],
        "tool_observations": preserved_observations,
        "route_history": [
            *state.get("route_history", []),
            f"repair_output:{review.repair_target}",
        ],
    }


def prepare_answer_repair(state: AgentState) -> dict:
    review = state["artifact_review"]
    return {
        "repair_feedback": review.reason,
        "route_history": [
            *state.get("route_history", []),
            "repair_output:answer",
        ],
    }


_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _numbers_in(text: str) -> list[float]:
    values = []
    for raw in _NUMBER.findall(str(text)):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def _ungrounded_answer_numbers(
    answer: str,
    rows: list[dict[str, Any]],
    data: dict[str, Any],
) -> list[str]:
    """Numbers a lookup answer states that appear nowhere in what it executed.

    A lookup reports a value read from the table, so every number it quotes
    should be findable in the result. This is the engine-agnostic half of the
    old "Lookup 匹配行没有产生非空答案值" check, which needed a QuerySpec and so
    never ran on the Pro path.

    Deliberately lenient — it reports only when *no* stated number is grounded,
    and accepts the row count, since answers legitimately say "共 N 条". A
    reformatted value (1709.107143 written as 1709.11) matches within tolerance.
    """
    stated = _numbers_in(answer)
    if not stated:
        return []
    grounded = {float(len(rows))}
    for key in ("rows", "result_rows", "evidence_rows", "answer_rows", "matched_rows_full"):
        for row in data.get(key) or []:
            if not isinstance(row, dict):
                continue
            for name, value in row.items():
                if str(name).startswith("_"):
                    continue
                grounded.update(_numbers_in(value))
    if not grounded:
        return []
    unmatched = [
        value
        for value in stated
        if not any(abs(value - known) <= max(0.01, abs(known) * 0.001) for known in grounded)
    ]
    # Only complain when the answer is entirely unsupported.
    if len(unmatched) < len(stated):
        return []
    return [f"{value:g}" for value in unmatched[:4]]


def _effective_operation(state: AgentState) -> str:
    """The task type, whichever engine produced it.

    Every deterministic review check used to be gated on `query_spec.operation`.
    The Pro engine never builds a QuerySpec, so all of them silently passed —
    "找到 12 条符合条件的记录", the first bug this project ever found, sailed
    through Pro's rule review. task_route is set by both graphs.
    """
    spec = state.get("query_spec")
    if spec is not None and spec.operation:
        return str(spec.operation)
    route = state.get("task_route")
    return str(getattr(route, "operation", "") or "")


def evidence_issues(state: AgentState) -> list[str]:
    """Data-level problems that are visible as soon as execution finishes.

    These used to run only in output_review, at the very end of the graph. By
    then a bad result has already been synthesized, rewritten and reviewed, and
    repairing it costs a whole extra round — which is how a repair could end up
    destroying a usable answer. They are checked at verify time now.

    Answer-shaped checks cannot move here: verify runs before synthesize, so
    there is no answer yet. Those stay in _rule_review.
    """
    observation = _latest_execution_observation(state)
    if observation is None:
        return []
    data = observation.data
    rows = data.get("rows") or data.get("result_rows") or data.get("evidence_rows") or []
    issues: list[str] = []
    if rows and isinstance(rows[0], dict):
        columns = list(rows[0].keys())
        if columns and all(
            re.fullmatch(r"column_\d+(?:_\d+)?", str(col)) for col in columns
        ):
            issues.append("证据表仍然只有占位列名，无法向用户解释字段含义。")
    if rows and isinstance(rows[0], dict) and not any(
        value not in (None, "")
        for row in rows
        if isinstance(row, dict)
        for key, value in row.items()
        if not str(key).startswith("_")
    ):
        issues.append("执行结果的所有字段都是空值，无法作为答案依据。")
    payload = state.get("input")
    requested_top_k = _requested_top_k(payload.user_query) if payload else None
    if requested_top_k and rows and len(rows) < requested_top_k:
        issues.append(
            f"用户要求前 {requested_top_k} 项，但当前结果只有 {len(rows)} 项。"
        )
    return issues


def _rule_review(state: AgentState) -> tuple[list[str], str]:
    if not state.get("retrieval_hits"):
        return [], "none"
    final = state.get("final_answer")
    result = state.get("compute_result")
    spec = state.get("query_spec")
    if final is None or not final.answer.strip():
        return ["最终答案为空。"], "answer"
    if result is not None and result.error == "clarification_required":
        return [], "none"
    if result is None or not result.success:
        return ["执行结果不可用。"], "explore"

    answer = final.answer.strip()
    observation = _latest_execution_observation(state)
    data = observation.data if observation else {}
    sandbox_execution = bool(
        observation
        and observation.tool_name == "run_pandas_sandbox"
        and observation.success
    )
    operation = _effective_operation(state)
    if operation == "lookup" and not sandbox_execution:
        if re.fullmatch(r"找到\s*\d+\s*条符合条件的记录。?", answer):
            return ["Lookup 只返回了记录数量，没有回答用户询问的字段。"], "plan"

    if operation == "analyze":
        if observation is None or observation.tool_name not in {
            "analyze_relationship",
            "build_summary_evidence",
        }:
            return ["分析任务没有执行对应的全表分析工具。"], "explore"
        if spec.analysis_type == "relationship" and not data.get("analyses"):
            return ["关系分析没有产生统计结果或有效的不可分析原因。"], "plan"

    evidence_rows = (
        data.get("rows")
        or data.get("result_rows")
        or data.get("evidence_rows")
        or []
    )
    if spec and operation == "lookup" and not sandbox_execution:
        answer_columns = data.get("answer_columns") or spec.answer_columns
        legacy_answer_column = (
            data.get("value_column") or spec.value_column or spec.metric
        )
        if not answer_columns and legacy_answer_column:
            answer_columns = [legacy_answer_column]
        answer_rows = data.get("answer_rows") or evidence_rows
        full_rows = data.get("matched_rows_full") or []
        if not answer_columns:
            return ["Lookup 计划没有明确的答案字段。"], "plan"
        missing = [
            column
            for column in answer_columns
            if full_rows and any(column not in row for row in full_rows)
        ]
        if missing:
            return [
                "完整匹配行中缺少答案字段：" + "、".join(missing)
            ], "plan"
        if not answer_rows or not any(
            row.get(column) not in (None, "")
            for row in answer_rows
            for column in answer_columns
        ):
            return ["Lookup 匹配行没有产生非空答案值。"], "plan"
    if operation == "lookup":
        ungrounded = _ungrounded_answer_numbers(answer, evidence_rows, data)
        if ungrounded:
            return [
                "答案中的数值 " + "、".join(ungrounded) + " 在执行结果里找不到对应值。"
            ], "plan"

    if evidence_rows:
        columns = list(evidence_rows[0].keys())
        if columns and all(re.fullmatch(r"column_\d+(?:_\d+)?", col) for col in columns):
            return ["证据表仍然只有占位列名，无法向用户解释字段含义。"], "explore"

    requested_top_k = _requested_top_k(state["input"].user_query)
    if requested_top_k and evidence_rows and len(evidence_rows) < requested_top_k:
        return [
            f"用户要求前 {requested_top_k} 项，但当前结果只有 {len(evidence_rows)} 项。"
        ], "explore"

    if spec and spec.operation == "visualize":
        return _review_chart(state, data)
    return [], "none"


def _review_chart(
    state: AgentState,
    data: dict[str, Any],
) -> tuple[list[str], str]:
    if not data or not data.get("rows"):
        return ["可视化任务没有生成有效图表数据。"], "chart"

    x_column = data.get("x_column")
    y_column = data.get("y_column")
    x_label = data.get("x_axis_label")
    y_label = data.get("y_axis_label")
    title = data.get("title")
    rows = data.get("rows") or []
    row_columns = set(rows[0]) if rows else set()

    if not x_column or not y_column or x_column == y_column:
        return ["图表横纵轴字段缺失或相同。"], "chart"
    if x_column not in row_columns or y_column not in row_columns:
        return ["图表轴字段与实际图表数据列不一致。"], "chart"
    if not x_label or not y_label or not title:
        return ["图表标题或横纵轴名称不完整。"], "chart"
    if _generic_column(x_column) or _generic_column(y_column):
        return ["图表使用了无法解释的占位列名。"], "explore"
    if not any(_as_number(row.get(y_column)) is not None for row in rows):
        return ["图表纵轴不是有效数值字段。"], "plan"

    query = _normalize(state["input"].user_query)
    table = _selected_table(state)
    if _asks_for_province_chart(state["input"].user_query):
        province_columns = [
            column
            for column in (table.columns if table else [])
            if re.search(r"省份|省级|所在省|所属省|province", column, re.I)
        ]
        derived_province = next(
            (
                item
                for item in reversed(state.get("tool_observations", []))
                if item.tool_name == "derive_dimension"
                and item.success
                and item.data.get("target_dimension") == "省份"
                and float(item.data.get("coverage") or 0.0) >= 0.8
            ),
            None,
        )
        if not province_columns and derived_province is None:
            return [
                "源表没有可验证的省份字段，不能从项目名称中猜测省份后直接出图。"
            ], "plan"
        invalid_labels = [
            str(row.get(x_column))
            for row in rows
            if not _is_province_level_label(row.get(x_column))
        ]
        if invalid_labels:
            return [
                "省份横轴包含非省级行政区或项目名称："
                + "、".join(invalid_labels[:6])
            ], "plan"
    if _asks_for_count_chart(state["input"].user_query):
        normalized_y = _normalize(y_column)
        count_named = bool(
            re.search(r"count|数量|栋数|记录数|个数|条数", normalized_y, re.I)
        )
        if data.get("aggregation") != "count" or not count_named:
            return [
                "用户要求统计数量，但图表没有执行分组计数，不能用其他数值字段求和后改名为数量。"
            ], "plan"
        plotted_total = sum(
            _as_number(row.get(y_column)) or 0.0 for row in rows
        )
        claimed_totals = [
            float(value)
            for value in re.findall(
                r"(?:共|合计|总计|覆盖)\s*\*{0,2}(\d+(?:\.\d+)?)\s*\*{0,2}\s*(?:栋|个|条|项|家)",
                state["final_answer"].answer,
                re.I,
            )
        ]
        if claimed_totals and any(
            abs(value - plotted_total) > 1e-9 for value in claimed_totals
        ):
            return [
                f"答案正文声称的总数 {claimed_totals[0]:g} 与图表分组总数 "
                f"{plotted_total:g} 不一致。"
            ], "answer"
        derived_dimension = next(
            (
                item
                for item in reversed(state.get("tool_observations", []))
                if item.tool_name == "derive_dimension" and item.success
            ),
            None,
        )
        if derived_dimension:
            source_column = str(derived_dimension.data.get("source_column") or "")
            source_rows = derived_dimension.data.get("rows") or []
            source_values = [
                str(row.get(source_column)).strip()
                for row in source_rows
                if row.get(source_column) not in (None, "")
            ]
            unique_entities = len(set(source_values))
            if (
                source_values
                and unique_entities < len(source_values)
                and plotted_total > unique_entities
            ):
                return [
                    f"实体计数包含重复源记录：{len(source_values)} 行中只有 "
                    f"{unique_entities} 个唯一的 {source_column}；请先按实体键去重再分组计数。"
                ], "plan"
    generic_leaves = {
        "金额",
        "比例",
        "占比",
        "名称",
        "数量",
        "时间",
        "日期",
        "年份",
        "年度",
        "月份",
        "数值",
    }
    explicit_columns = [
        column
        for column in (table.columns if table else [])
        if len(_normalize(_leaf_column(column))) >= 2
        and not _generic_column(_leaf_column(column))
        and _leaf_column(column) not in generic_leaves
        and _normalize(_leaf_column(column)) in query
    ]
    selected = {_normalize(x_column), _normalize(y_column)}
    missing = [
        column
        for column in explicit_columns
        if not any(
            _normalize(column) in chosen or chosen in _normalize(column)
            for chosen in selected
        )
    ]
    if missing:
        return [
            "用户明确提到的字段没有用于图表轴：" + "、".join(missing)
        ], "plan"
    return [], "none"


def _asks_for_count_chart(query: str) -> bool:
    return bool(
        re.search(
            r"多少栋|栋数|数量|多少个|个数|\bcount\b|number\s+of",
            query,
            re.I,
        )
    )


def _asks_for_province_chart(query: str) -> bool:
    return bool(re.search(r"省份|省级行政区|各省|\bprovinces?\b", query, re.I))


def _is_province_level_label(value: Any) -> bool:
    normalized = re.sub(
        r"\s+|特别行政区$|维吾尔自治区$|壮族自治区$|回族自治区$|自治区$|省$|市$",
        "",
        str(value or ""),
    )
    return normalized in {
        "北京", "天津", "上海", "重庆",
        "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏", "浙江", "安徽",
        "福建", "江西", "山东", "河南", "湖北", "湖南", "广东", "海南",
        "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾",
        "内蒙古", "广西", "西藏", "宁夏", "新疆", "香港", "澳门",
    }


def _llm_review(state: AgentState) -> ArtifactReview:
    from tabrec_agent.integrations.qwen_planner import (
        _extract_json,
        chat_with_qwen,
        planner_available,
    )

    config = state["config"]
    if not planner_available(config):
        return ArtifactReview(
            passed=True,
            reason="LLM reviewer unavailable; rule checks passed.",
            reviewer="rules",
        )

    observation = _latest_execution_observation(state)
    payload = {
        "question": state["input"].contextual_query(),
        "query_spec": state["query_spec"].model_dump()
        if state.get("query_spec")
        else None,
        "answer": state["final_answer"].answer,
        "execution": _truncate(
            _review_execution_view(observation.data if observation else {})
        ),
        "citations": [
            item.model_dump()
            for item in state["compute_result"].cited_cells[:12]
        ],
    }
    prompt = """Review one completed spreadsheet answer.
Check whether the answer directly addresses the question, evidence columns support
the answer, requested filters/ranking/count are preserved, and chart title/x/y
semantics match the question.

Do not recompute values and do not reject merely for writing style.
If a Lookup selected the wrong answer field or omitted the requested field from
evidence, use repair_target=plan, not answer. Use answer only for wording defects
when the executed answer fields and values are already correct.
Return JSON only:
{
  "passed": true,
  "reason": "brief Chinese reason",
  "issues": [],
  "repair_target": "none | answer | evidence | chart | plan | explore"
}

Payload:
""" + json.dumps(payload, ensure_ascii=False, default=str, indent=2)
    raw = _extract_json(
        chat_with_qwen(
            [
                {
                    "role": "system",
                    "content": "You are a strict spreadsheet result reviewer.",
                },
                {"role": "user", "content": prompt},
            ],
            config,
            purpose="output_review",
        )
    )
    target = raw.get("repair_target", "none")
    if target not in {"none", "answer", "evidence", "chart", "plan", "explore"}:
        target = "plan"
    return ArtifactReview(
        passed=bool(raw.get("passed")),
        reason=str(raw.get("reason") or ""),
        issues=[str(item) for item in (raw.get("issues") or [])],
        repair_target=target,
        reviewer=f"dashscope:{config.planner_model}",
    )


def _latest_execution_observation(state: AgentState) -> Any | None:
    return next(
        (
            item
            for item in reversed(state.get("tool_observations", []))
            if item.tool_name
            in {
                "execute_table_plan",
                "run_calculation",
                "run_pandas_sandbox",
                "generate_chart",
                "analyze_relationship",
                "build_summary_evidence",
            }
            and item.success
        ),
        None,
    )


def _selected_table(state: AgentState) -> Any | None:
    tables = state.get("retrieved_tables") or []
    if not tables:
        return None
    decision = state.get("source_decision")
    selected_id = getattr(decision, "selected_table_id", None)
    if selected_id:
        selected = next(
            (table for table in tables if table.table_id == selected_id),
            None,
        )
        if selected is not None:
            return selected
    spec = state.get("query_spec")
    index = spec.target_table_index if spec else 0
    return tables[min(max(index, 0), len(tables) - 1)]


def _requested_top_k(query: str) -> int | None:
    match = re.search(r"(?:前|top\s*)([一二三四五六七八九十\d]+)", query, re.I)
    if not match:
        return None
    value = match.group(1)
    chinese = {
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }
    try:
        return int(value)
    except ValueError:
        return chinese.get(value)


def _generic_column(value: str) -> bool:
    return bool(re.fullmatch(r"(?:column_?\d+|\d+)(?:_\d+)?", str(value), re.I))


def _leaf_column(value: str) -> str:
    return re.split(r"\s*>\s*", str(value))[-1]


def _normalize(value: Any) -> str:
    return re.sub(r"[\s>_\-:/（）()]+", "", str(value)).lower()


def _as_number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _is_deterministic_numeric_total(state: AgentState) -> bool:
    spec = state.get("query_spec")
    if not spec or spec.operation != "lookup":
        return False
    query = state["input"].user_query.lower()
    if not any(
        token in query
        for token in ("quantity", "amount", "total", "数量", "金额", "总计", "合计")
    ):
        return False
    observation = _latest_execution_observation(state)
    data = observation.data if observation else {}
    rows = data.get("answer_rows") or []
    columns = data.get("answer_columns") or []
    if len(columns) != 1 or len(rows) <= 1:
        return False
    return all(_as_number(row.get(columns[0])) is not None for row in rows)


def _is_deterministic_period_comparison(state: AgentState) -> bool:
    spec = state.get("query_spec")
    result = state.get("compute_result")
    if (
        not spec
        or spec.operation not in {"compare", "calculate"}
        or spec.aggregation not in {"growth", "difference", "ratio"}
        or not spec.baseline_period
        or not spec.target_period
        or spec.validation_issues
        or result is None
        or not result.success
        or _as_number(result.value) is None
    ):
        return False

    query = state["input"].user_query.lower()
    percentage_requested = any(
        token in query
        for token in (
            "%",
            "percent",
            "percentage",
            "growth rate",
            "增长率",
            "增幅",
            "百分比",
            "百分之",
        )
    )
    ratio_requested = any(
        token in query for token in ("ratio", "倍", "比值", "比例")
    )
    expected = "ratio" if ratio_requested else "growth" if percentage_requested else "difference"
    if spec.aggregation != expected:
        return False

    observation = _latest_execution_observation(state)
    data = observation.data if observation else {}
    result_rows = data.get("result_rows") or data.get("evidence_rows") or []
    return bool(
        observation
        and observation.tool_name == "run_calculation"
        and observation.success
        and data.get("operation") == spec.aggregation
        and data.get("rows_used", 0) >= 2
        and len(result_rows) >= 2
        and len(result.cited_cells) >= 2
    )


def _is_deterministic_sandbox_chart(state: AgentState) -> bool:
    spec = state.get("query_spec")
    if not spec or spec.operation != "visualize":
        return False
    observation = _latest_execution_observation(state)
    if (
        observation is None
        or observation.tool_name != "generate_chart"
        or not observation.success
        or observation.data.get("source") != "pandas_sandbox"
    ):
        return False
    data = observation.data
    rows = data.get("rows") or []
    x_column = str(data.get("x_column") or "")
    y_column = str(data.get("y_column") or "")
    generic = {"x", "y", "category", "categories", "value", "values"}
    return bool(
        rows
        and x_column
        and y_column
        and x_column != y_column
        and x_column.lower() not in generic
        and y_column.lower() not in generic
        and all(x_column in row and y_column in row for row in rows)
        and any(_as_number(row.get(y_column)) is not None for row in rows)
    )


def _truncate(value: Any, limit: int = 7000) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= limit else {"truncated": True, "preview": text[:limit]}


def _review_execution_view(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    view = dict(data)
    if view.get("evidence_source") == "source_preview":
        # Reviewing a preview of the table's first rows as if it supported the
        # answer is how an ungrounded answer passes review.
        view.pop("evidence_rows", None)
        view["evidence_note"] = (
            "本次执行没有产生可追溯的证据行，下方数据仅为表格预览，不能作为答案依据。"
        )
    full_rows = view.get("matched_rows_full")
    if isinstance(full_rows, list) and len(full_rows) > 12:
        view["matched_rows_full"] = full_rows[:12]
        view["matched_rows_full_truncated"] = len(full_rows) - 12
    return view
