from __future__ import annotations

import re
from numbers import Number
from typing import Any

from tabrec_agent.pandas_sandbox import SandboxValidationError, validate_pandas_code
from tabrec_agent.schemas import QuerySpec, TableIR


SUPPORTED_OPERATIONS = {
    "lookup",
    "calculate",
    "visualize",
    "compare",
    "summarize",
    "analyze",
    "clarify",
}


def assess_query_spec(
    user_query: str,
    spec: QuerySpec,
    tables: list[TableIR],
) -> QuerySpec:
    """Turn the planner's self-rating into a conservative executable confidence."""

    planner_confidence = (
        spec.planner_confidence
        if spec.planner_confidence is not None
        else spec.confidence
    )
    checks: dict[str, bool] = {}
    issues: list[str] = []
    critical_issues: list[str] = []

    def check(name: str, passed: bool, issue: str, *, critical: bool = False) -> None:
        checks[name] = bool(passed)
        if passed:
            return
        issues.append(issue)
        if critical:
            critical_issues.append(issue)

    check(
        "operation_supported",
        spec.operation in SUPPORTED_OPERATIONS,
        "任务类型缺失或不受支持。",
        critical=True,
    )

    indices = spec.target_table_indices or [spec.target_table_index]
    indices = list(dict.fromkeys(indices))
    valid_indices = [
        index for index in indices if isinstance(index, int) and 0 <= index < len(tables)
    ]
    check(
        "target_tables_valid",
        bool(valid_indices) and len(valid_indices) == len(indices),
        "目标表索引无效或没有选择目标表。",
        critical=True,
    )
    selected_tables = [tables[index] for index in valid_indices]
    check(
        "target_tables_have_data",
        bool(selected_tables)
        and all(table.columns and table.rows for table in selected_tables),
        "目标表没有可执行的字段或数据行。",
        critical=True,
    )

    primary = selected_tables[0] if selected_tables else None
    primary_columns = set(primary.columns if primary else [])
    referenced = [
        value
        for value in (
            spec.metric,
            spec.x_column,
            spec.y_column,
            spec.value_column,
            *spec.answer_columns,
            spec.group_by,
            spec.sort_by,
            spec.analysis_target_column,
            *spec.analysis_columns,
        )
        if value
    ]
    check(
        "referenced_columns_exist",
        bool(primary) and all(column in primary_columns for column in referenced),
        "计划引用了目标表中不存在的字段。",
        critical=True,
    )

    filters_valid = bool(primary) and all(
        condition.get("column") in primary_columns
        and condition.get("operator")
        in {"==", "!=", "contains", ">", ">=", "<", "<=", "in"}
        and condition.get("match_mode", "auto")
        in {"exact_text", "numeric", "date", "auto"}
        and condition.get("value") is not None
        for condition in spec.filter_conditions
    )
    check(
        "filter_conditions_valid",
        filters_valid,
        "筛选条件缺少真实字段、操作符或筛选值。",
        critical=True,
    )

    operation = spec.operation
    uses_sandbox = spec.execution_strategy == "pandas_sandbox"
    if uses_sandbox:
        try:
            validate_pandas_code(spec.pandas_code)
        except SandboxValidationError as error:
            sandbox_issue = str(error)
            sandbox_valid = False
        else:
            sandbox_issue = ""
            sandbox_valid = True
        check(
            "pandas_sandbox_code_valid",
            sandbox_valid,
            sandbox_issue or "Pandas 沙箱脚本无效。",
            critical=True,
        )
    elif operation == "lookup":
        answer_columns = spec.answer_columns or [
            column for column in (spec.value_column or spec.metric,) if column
        ]
        check(
            "lookup_answer_column_present",
            bool(answer_columns)
            and all(column in primary_columns for column in answer_columns),
            "Lookup 计划没有指定用户真正询问的回答字段。",
            critical=True,
        )
        if spec.dataframe_steps:
            dataframe_valid, dataframe_issue = _validate_dataframe_steps(
                spec,
                selected_tables,
            )
            check(
                "lookup_dataframe_steps_valid",
                dataframe_valid,
                dataframe_issue,
                critical=True,
            )
    elif operation == "calculate":
        if spec.dataframe_steps:
            dataframe_valid, dataframe_issue = _validate_dataframe_steps(
                spec,
                selected_tables,
            )
            check(
                "dataframe_steps_valid",
                dataframe_valid,
                dataframe_issue,
                critical=True,
            )
        else:
            aggregation_ready = spec.aggregation != "none"
            value_ready = spec.aggregation == "count" or bool(
                (spec.value_column or spec.y_column or spec.metric) in primary_columns
            )
            check(
                "calculation_aggregation_present",
                aggregation_ready,
                "计算计划没有指定聚合方式。",
                critical=True,
            )
            check(
                "calculation_value_column_present",
                value_ready,
                "计算计划没有指定有效数值字段。",
                critical=True,
            )
            if spec.aggregation in {"growth", "difference", "ratio"}:
                check(
                    "periods_present",
                    bool(spec.baseline_period and spec.target_period),
                    "增长、差值或比率计算缺少基准对象或目标对象。",
                    critical=True,
                )
    elif operation == "visualize":
        x_column = spec.group_by or spec.x_column
        y_column = spec.y_column or spec.value_column
        is_count_chart = spec.aggregation == "count"
        check(
            "chart_axes_present",
            bool(
                x_column
                and x_column in primary_columns
                and (
                    is_count_chart
                    or (
                        y_column
                        and y_column in primary_columns
                        and x_column != y_column
                    )
                )
            ),
            "可视化计划缺少有效且不同的横纵轴字段。",
            critical=True,
        )
        check(
            "chart_labels_present",
            bool(spec.chart_title and spec.x_axis_label and spec.y_axis_label),
            "可视化计划缺少标题或横纵轴名称。",
        )
        check(
            "chart_value_is_numeric",
            bool(
                is_count_chart
                or (primary and y_column and _column_is_numeric(primary, y_column))
            ),
            "可视化纵轴没有可识别的数值数据。",
            critical=True,
        )
    elif operation == "compare":
        if spec.dataframe_steps:
            dataframe_valid, dataframe_issue = _validate_dataframe_steps(
                spec,
                selected_tables,
            )
            check(
                "comparison_dataframe_steps_valid",
                dataframe_valid,
                dataframe_issue,
                critical=True,
            )
        else:
            value_column = spec.value_column or spec.y_column or spec.metric
            period_comparison = (
                spec.aggregation in {"growth", "difference", "ratio"}
                and bool(spec.baseline_period and spec.target_period)
            )
            comparison_shape_ready = (
                len(valid_indices) >= 2
                or bool(spec.group_by or spec.x_column)
                or period_comparison
            )
            check(
                "comparison_shape_present",
                comparison_shape_ready,
                "比较计划既没有多张目标表、分组维度，也没有两个比较时间点。",
                critical=True,
            )
            check(
                "comparison_value_column_present",
                bool(value_column and value_column in primary_columns),
                "比较计划没有指定有效指标字段。",
                critical=True,
            )
            if len(selected_tables) >= 2 and value_column:
                check(
                    "comparison_column_exists_in_all_tables",
                    all(value_column in table.columns for table in selected_tables),
                    "比较指标并非存在于所有目标表中。",
                    critical=True,
                )
        if (
            not uses_sandbox
            and spec.aggregation in {"growth", "difference", "ratio"}
        ):
            check(
                "comparison_periods_present",
                bool(spec.baseline_period and spec.target_period),
                "增长、差值或比率比较缺少基准对象或目标对象。",
                critical=True,
            )
    elif operation == "summarize":
        check(
            "summary_focus_present",
            bool(spec.answer_instruction or spec.metric or spec.value_column),
            "总结计划没有说明总结重点。",
        )
    elif operation == "analyze":
        if spec.dataframe_steps:
            dataframe_valid, dataframe_issue = _validate_dataframe_steps(
                spec,
                selected_tables,
            )
            check(
                "analysis_dataframe_steps_valid",
                dataframe_valid,
                dataframe_issue,
                critical=True,
            )
        check(
            "analysis_type_present",
            spec.analysis_type in {"relationship", "summary", "auto"},
            "分析计划缺少有效的分析类型。",
            critical=True,
        )
        if spec.analysis_type == "relationship":
            check(
                "analysis_columns_present",
                len(spec.analysis_columns) >= 2,
                "关系分析至少需要两个字段。",
                critical=True,
            )
    elif operation == "clarify":
        check(
            "clarification_question_present",
            bool(spec.answer_instruction.strip()),
            "澄清计划没有提供需要追问用户的问题。",
            critical=True,
        )

    requested_top_k = _requested_top_k(user_query)
    if requested_top_k is not None:
        check(
            "top_k_preserved",
            spec.limit == requested_top_k,
            f"用户要求前 {requested_top_k} 项，但计划 limit={spec.limit}。",
            critical=True,
        )

    temporal_year = _explicit_temporal_boundary(user_query)
    if temporal_year is not None:
        represented_values = [
            condition.get("value") for condition in spec.filter_conditions
        ] + [spec.baseline_period, spec.target_period, spec.pandas_code]
        check(
            "temporal_boundary_preserved",
            any(str(temporal_year) in str(value) for value in represented_values),
            f"问题中的时间边界 {temporal_year} 没有进入筛选或期间参数。",
            critical=True,
        )

    if operation in {"calculate", "visualize", "compare"} and _asks_for_grouping(
        user_query
    ):
        check(
            "grouping_preserved",
            bool(spec.group_by or spec.x_column or uses_sandbox),
            "问题要求按类别/逐项处理，但计划没有分组或横轴字段。",
            critical=True,
        )

    if operation != "clarify" and _asks_for_province_grouping(user_query):
        province_columns = [
            column
            for table in selected_tables
            for column in table.columns
            if re.search(r"省份|省级|所在省|所属省|province", column, re.I)
        ]
        planned_dimension = spec.group_by or spec.x_column or ""
        check(
            "province_dimension_available",
            bool(province_columns),
            "用户要求按省份统计，但源表没有可验证的省份字段；不能用城市、区县或项目名称代替。",
            critical=True,
        )
        check(
            "province_dimension_preserved",
            bool(re.search(r"省份|省级|所在省|所属省|province", planned_dimension, re.I)),
            "计划没有把省份作为真实分组维度。",
            critical=True,
        )

    structural_confidence = (
        sum(1 for passed in checks.values() if passed) / len(checks)
        if checks
        else 0.0
    )
    if critical_issues:
        structural_confidence = min(structural_confidence, 0.45)

    effective_confidence = min(planner_confidence, structural_confidence)
    return spec.model_copy(
        update={
            "confidence": round(effective_confidence, 3),
            "planner_confidence": round(planner_confidence, 3),
            "structural_confidence": round(structural_confidence, 3),
            "validation_checks": checks,
            "validation_issues": issues,
        }
    )


def _validate_dataframe_steps(
    spec: QuerySpec,
    selected_tables: list[TableIR],
) -> tuple[bool, str]:
    if not selected_tables:
        return False, "DataFrame 计划没有可用的目标表。"

    available = set(selected_tables[0].columns)
    terminal_count = 0

    def source_columns_exist(columns: list[str]) -> tuple[bool, str]:
        missing = [column for column in columns if column not in available]
        if missing:
            return False, f"DataFrame 计划引用了不存在的字段：{missing}。"
        base_sources = [
            column for column in columns if column in selected_tables[0].columns
        ]
        for table in selected_tables[1:]:
            absent = [column for column in base_sources if column not in table.columns]
            if absent:
                return False, f"字段 {absent} 并非存在于所有目标工作表中。"
        return True, ""

    for index, step in enumerate(spec.dataframe_steps):
        if step.type == "derive":
            source_columns = [step.left_column]
            if step.right_column:
                source_columns.append(step.right_column)
            valid, issue = source_columns_exist(source_columns)
            if not valid:
                return False, f"DataFrame 第 {index + 1} 步：{issue}"
            if step.operator not in {"is_null", "not_null"} and not (
                step.right_column or step.value is not None
            ):
                return False, f"DataFrame 第 {index + 1} 步缺少右侧字段或常量。"
            available.add(step.output_column)
            continue

        if step.type == "filter":
            sources = [step.column]
            if step.right_column:
                sources.append(step.right_column)
            valid, issue = source_columns_exist(sources)
            if not valid:
                return False, f"DataFrame 第 {index + 1} 步：{issue}"
            if step.operator not in {"truthy", "falsy"} and not (
                step.right_column or step.value is not None
            ):
                return False, f"DataFrame 第 {index + 1} 步缺少比较值。"
            continue

        if step.type == "rank":
            valid, issue = source_columns_exist([step.by])
            if not valid:
                return False, f"DataFrame 第 {index + 1} 步：{issue}"
            continue

        terminal_count += 1
        if index != len(spec.dataframe_steps) - 1:
            return False, "DataFrame aggregate/select 必须是计划的最后一步。"
        if step.type == "select":
            valid, issue = source_columns_exist(step.columns)
            if not valid:
                return False, issue
            continue

        valid, issue = source_columns_exist(step.group_by)
        if not valid:
            return False, issue
        for metric in step.metrics:
            if metric.operator != "count" and not metric.column:
                return False, f"指标 {metric.name} 缺少计算字段。"
            if metric.column:
                valid, issue = source_columns_exist([metric.column])
                if not valid:
                    return False, f"指标 {metric.name}：{issue}"

    if terminal_count != 1:
        return False, "DataFrame 计划必须且只能包含一个最终 aggregate/select 步骤。"
    return True, "DataFrame 多步计划无效。"


def _column_is_numeric(table: TableIR, column: str) -> bool:
    values = [
        row.get(column)
        for row in table.rows[:100]
        if row.get(column) not in (None, "")
    ]
    if not values:
        return False
    numeric_count = sum(_as_number(value) is not None for value in values)
    return numeric_count >= max(1, (len(values) + 1) // 2)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, Number):
        return float(value)
    normalized = str(value).replace(",", "").replace("%", "").strip()
    match = re.search(r"[-+]?\d+(?:\.\d+)?", normalized)
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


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


def _explicit_temporal_boundary(query: str) -> int | None:
    if not re.search(r"之前|以前|之后|以后|早于|晚于|before|after", query, re.I):
        return None
    match = re.search(r"(?:19|20)\d{2}", query)
    return int(match.group()) if match else None


def _asks_for_grouping(query: str) -> bool:
    return bool(
        re.search(
            r"(?:各|每个|逐|按[^，。,.]{0,8})(?:地区|区域|部门|类别|班级|月份|"
            r"年份|年度|产品|项目|城市|省份|省级|sheet|worksheet)|\b(?:by|per)\b",
            query,
            re.I,
        )
    )


def _asks_for_province_grouping(query: str) -> bool:
    return bool(
        re.search(
            r"(?:各|每个|逐|按[^，。,.]{0,8})?(?:省份|省级行政区|各省)|"
            r"\b(?:province|provinces)\b",
            query,
            re.I,
        )
    )
