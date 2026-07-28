from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Any

import pandas as pd

from tabrec_agent.schemas import TableIR


def profile_table(
    table: TableIR,
    columns: list[str] | None = None,
    *,
    sample_limit: int = 5,
) -> dict[str, Any]:
    """Build an all-row, JSON-safe profile for a parsed table."""

    frame = _frame(table)
    column_aliases = {
        str(original): str(effective)
        for original, effective in zip(table.columns, frame.columns)
        if str(original) != str(effective)
    }
    effective_columns = (
        [str(column_aliases.get(column, column)) for column in columns]
        if columns
        else None
    )
    selected = _selected_columns(frame, effective_columns)
    profiles = {
        column: _profile_series(frame[column])
        for column in selected
    }
    constant_columns = [
        column
        for column, profile in profiles.items()
        if profile["non_null_count"] > 0 and profile["unique_count"] <= 1
    ]
    warnings = []
    if frame.empty:
        warnings.append("表格没有可分析的数据行。")
    if constant_columns:
        warnings.append("以下字段为常量，不能用于相关性分析：" + "、".join(constant_columns))
    return {
        "table_id": table.table_id,
        "title": table.title,
        "sheet_name": table.sheet_name,
        "row_count": int(len(frame)),
        "column_count": len(selected),
        "columns": profiles,
        "column_aliases": column_aliases,
        "constant_columns": constant_columns,
        "sample_rows": _representative_records(frame[selected], sample_limit),
        "warnings": warnings,
    }


def analyze_relationship(
    table: TableIR,
    columns: list[str],
    *,
    target_column: str | None = None,
    significance_level: float = 0.05,
) -> dict[str, Any]:
    """Analyze relationships with methods selected from actual column types."""

    frame = _frame(table)
    selected = _selected_columns(frame, columns)
    if len(selected) < 2:
        raise ValueError("Relationship analysis requires at least two valid columns")

    profiles = {
        column: _profile_series(frame[column])
        for column in selected
    }
    if target_column and target_column not in selected:
        raise ValueError(f"Target column not found in analysis columns: {target_column}")
    pairs = (
        [(column, target_column) for column in selected if column != target_column]
        if target_column and len(selected) > 2
        else list(combinations(selected[:6], 2))
    )
    analyses = []
    warnings = []
    for left, right in pairs:
        left_kind = profiles[left]["type"]
        right_kind = profiles[right]["type"]
        if left_kind == "numeric" and right_kind == "numeric":
            analysis = _numeric_relationship(
                frame,
                left,
                right,
                significance_level,
            )
        elif left_kind == "categorical" and right_kind == "categorical":
            analysis = _categorical_relationship(
                frame,
                left,
                right,
                significance_level,
            )
        else:
            category = left if left_kind == "categorical" else right
            numeric = right if category == left else left
            analysis = _mixed_relationship(
                frame,
                category,
                numeric,
                significance_level,
            )
        analyses.append(analysis)
        warnings.extend(analysis.get("warnings") or [])

    return {
        "table_id": table.table_id,
        "method": "type_aware_relationship_analysis",
        "columns": selected,
        "target_column": target_column,
        "column_profiles": profiles,
        "analyses": analyses,
        "significance_level": significance_level,
        "warnings": list(dict.fromkeys(warnings)),
        "interpretation_hint": _relationship_hint(analyses, significance_level),
    }


def build_summary_evidence(table: TableIR) -> dict[str, Any]:
    """Build compact evidence for table-purpose and open summary questions."""

    profile = profile_table(table, sample_limit=7)
    frame = _frame(table)
    numeric_columns = {
        column: details
        for column, details in profile["columns"].items()
        if details["type"] == "numeric"
    }
    categorical_columns = {
        column: details
        for column, details in profile["columns"].items()
        if details["type"] == "categorical"
    }
    total_rows = []
    for index, row in frame.iterrows():
        text = " ".join(str(value) for value in row.tolist() if not _missing(value))
        if any(term in text.lower() for term in ("合计", "总计", "小计", "total")):
            total_rows.append({"row": int(index), "values": _clean_record(row)})
        if len(total_rows) >= 8:
            break

    quality_issues = list(profile["warnings"])
    missing_columns = [
        column
        for column, details in profile["columns"].items()
        if details["missing_count"] > 0
    ]
    if missing_columns:
        quality_issues.append("存在缺失值的字段：" + "、".join(missing_columns[:12]))

    return {
        "table_id": table.table_id,
        "workbook": table.workbook_id,
        "sheet_name": table.sheet_name,
        "title": table.title,
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "column_names": list(profile["columns"]),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "representative_rows": profile["sample_rows"],
        "detected_total_rows": total_rows,
        "quality_issues": list(dict.fromkeys(quality_issues)),
        "summary_instruction": (
            "结合标题、字段、代表性记录、数值范围和合计行，说明表格的业务目的、"
            "主要内容、关键数据和数据质量问题；不要只复述行列数。"
        ),
    }


def _numeric_relationship(
    frame: pd.DataFrame,
    left: str,
    right: str,
    alpha: float,
) -> dict[str, Any]:
    from scipy import stats

    pair = pd.DataFrame(
        {left: _numeric(frame[left]), right: _numeric(frame[right])}
    ).dropna()
    warnings = []
    if len(pair) < 3:
        return _insufficient(left, right, len(pair), "有效配对样本少于 3 个。")
    constant = [column for column in (left, right) if pair[column].nunique() <= 1]
    if constant:
        return {
            "columns": [left, right],
            "method": "variation_check",
            "sample_size": int(len(pair)),
            "status": "not_analyzable",
            "constant_columns": constant,
            "conclusion": "常量字段没有变化，无法计算有意义的相关关系。",
            "warnings": ["常量字段：" + "、".join(constant)],
        }
    pearson_r, pearson_p = stats.pearsonr(pair[left], pair[right])
    spearman_r, spearman_p = stats.spearmanr(pair[left], pair[right])
    if len(pair) < 10:
        warnings.append("样本量小于 10，相关性结论需要谨慎解释。")
    return {
        "columns": [left, right],
        "method": "correlation",
        "sample_size": int(len(pair)),
        "status": "completed",
        "pearson_r": _round(pearson_r),
        "pearson_p_value": _round(pearson_p),
        "spearman_rho": _round(spearman_r),
        "spearman_p_value": _round(spearman_p),
        "significant": bool(pearson_p < alpha),
        "conclusion": _correlation_conclusion(float(pearson_r), float(pearson_p), alpha),
        "warnings": warnings,
    }


def _categorical_relationship(
    frame: pd.DataFrame,
    left: str,
    right: str,
    alpha: float,
) -> dict[str, Any]:
    from scipy import stats

    pair = frame[[left, right]].dropna().astype(str)
    if len(pair) < 3:
        return _insufficient(left, right, len(pair), "有效配对样本少于 3 个。")
    contingency = pd.crosstab(pair[left], pair[right])
    if min(contingency.shape) < 2:
        return {
            "columns": [left, right],
            "method": "variation_check",
            "sample_size": int(len(pair)),
            "status": "not_analyzable",
            "conclusion": "至少一个类别字段只有单一取值，无法执行卡方检验。",
            "contingency_table": contingency.to_dict(orient="index"),
            "warnings": ["类别变化不足。"],
        }
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency, correction=False)
    denominator = len(pair) * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = math.sqrt(float(chi2) / denominator) if denominator else 0.0
    warnings = []
    if (expected < 5).any():
        warnings.append("部分期望频数小于 5，卡方检验结论需要谨慎解释。")
    return {
        "columns": [left, right],
        "method": "chi_square",
        "sample_size": int(len(pair)),
        "status": "completed",
        "chi_square": _round(chi2),
        "p_value": _round(p_value),
        "degrees_of_freedom": int(dof),
        "cramers_v": _round(cramers_v),
        "significant": bool(p_value < alpha),
        "contingency_table": contingency.to_dict(orient="index"),
        "conclusion": (
            f"p={p_value:.4f} {'小于' if p_value < alpha else '不小于'} {alpha}，"
            + ("存在统计显著关联。" if p_value < alpha else "当前样本不足以证明存在显著关联。")
        ),
        "warnings": warnings,
    }


def _mixed_relationship(
    frame: pd.DataFrame,
    category: str,
    numeric: str,
    alpha: float,
) -> dict[str, Any]:
    from scipy import stats

    pair = pd.DataFrame(
        {category: frame[category], numeric: _numeric(frame[numeric])}
    ).dropna()
    grouped = {
        str(name): {
            "count": int(len(values)),
            "mean": _round(values.mean()),
            "median": _round(values.median()),
            "min": _round(values.min()),
            "max": _round(values.max()),
        }
        for name, values in pair.groupby(category, dropna=True)[numeric]
    }
    arrays = [
        values.to_numpy()
        for _, values in pair.groupby(category, dropna=True)[numeric]
        if len(values) > 0
    ]
    if len(arrays) < 2:
        return {
            "columns": [category, numeric],
            "method": "group_profile",
            "sample_size": int(len(pair)),
            "status": "not_analyzable",
            "group_statistics": grouped,
            "conclusion": "类别字段不足两个有效组，无法比较组间差异。",
            "warnings": ["类别变化不足。"],
        }
    statistic, p_value = stats.kruskal(*arrays)
    warnings = []
    if len(pair) < 10 or min(len(array) for array in arrays) < 5:
        warnings.append("总样本或部分分组样本较小，组间检验结论需要谨慎解释。")
    return {
        "columns": [category, numeric],
        "method": "kruskal_wallis",
        "sample_size": int(len(pair)),
        "status": "completed",
        "statistic": _round(statistic),
        "p_value": _round(p_value),
        "significant": bool(p_value < alpha),
        "group_statistics": grouped,
        "conclusion": (
            f"p={p_value:.4f}，"
            + ("不同组的数值分布存在显著差异。" if p_value < alpha else "当前样本不足以证明组间存在显著差异。")
        ),
        "warnings": warnings,
    }


def _relationship_hint(analyses: list[dict[str, Any]], alpha: float) -> str:
    completed = [item for item in analyses if item.get("status") == "completed"]
    blocked = [item for item in analyses if item.get("status") != "completed"]
    return (
        f"共完成 {len(completed)} 组统计分析，{len(blocked)} 组因样本或变化不足无法分析。"
        f"解释时报告统计量、p 值和样本限制；显著性阈值为 {alpha}。"
    )


def _profile_series(series: pd.Series) -> dict[str, Any]:
    non_null = series[~series.map(_missing)]
    numeric = _numeric(non_null)
    numeric_count = int(numeric.notna().sum())
    kind = "numeric" if len(non_null) >= 2 and numeric_count / len(non_null) >= 0.8 else "categorical"
    base = {
        "type": kind,
        "non_null_count": int(len(non_null)),
        "missing_count": int(len(series) - len(non_null)),
        "unique_count": int(non_null.astype(str).nunique()),
    }
    if kind == "numeric":
        values = numeric.dropna()
        base.update(
            {
                "min": _round(values.min()),
                "max": _round(values.max()),
                "mean": _round(values.mean()),
                "median": _round(values.median()),
                "std": _round(values.std()) if len(values) > 1 else 0.0,
                "sum": _round(values.sum()),
            }
        )
    else:
        counts = non_null.astype(str).value_counts().head(10)
        base["top_values"] = {str(key): int(value) for key, value in counts.items()}
    return base


def _frame(table: TableIR) -> pd.DataFrame:
    frame = pd.DataFrame(table.rows, columns=table.columns)
    frame = frame.reset_index(drop=True)
    if frame.empty or not all(_generic_column(column) for column in frame.columns):
        return frame

    header_index = _embedded_header_index(frame)
    if header_index is None:
        return frame
    headers = _deduplicate_headers(
        [
            str(value).strip() if not _missing(value) else str(column)
            for column, value in frame.loc[header_index].items()
        ]
    )
    frame = frame.iloc[header_index + 1 :].copy().reset_index(drop=True)
    frame.columns = headers
    return frame


def _embedded_header_index(frame: pd.DataFrame) -> int | None:
    candidates = []
    width = len(frame.columns)
    for index in range(min(len(frame), 8)):
        values = [value for value in frame.iloc[index].tolist() if not _missing(value)]
        labels = [
            str(value).strip()
            for value in values
            if _numeric(pd.Series([value])).isna().all()
        ]
        unique_ratio = len(set(labels)) / len(labels) if labels else 0.0
        label_ratio = len(labels) / width if width else 0.0
        if len(labels) >= 2 and label_ratio >= 0.5 and unique_ratio >= 0.6:
            candidates.append((len(set(labels)), len(labels), index))
    if not candidates:
        return None
    return max(candidates)[2]


def _deduplicate_headers(values: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    headers = []
    for index, raw in enumerate(values, start=1):
        base = raw or f"column_{index}"
        counts[base] = counts.get(base, 0) + 1
        headers.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return headers


def _generic_column(value: Any) -> bool:
    return bool(re.fullmatch(r"column_?\d+(?:_\d+)?", str(value), re.I))


def _selected_columns(frame: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if not columns:
        return [str(column) for column in frame.columns]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("Columns not found: " + ", ".join(missing))
    return list(dict.fromkeys(columns))


def _numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _representative_records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    if frame.empty or limit <= 0:
        return []
    if len(frame) <= limit:
        indices = list(frame.index)
    else:
        indices = sorted(
            set(
                [0, 1, len(frame) // 2, len(frame) - 2, len(frame) - 1][
                    :limit
                ]
            )
        )
    return [_clean_record(frame.loc[index]) for index in indices]


def _clean_record(row: pd.Series) -> dict[str, Any]:
    clean = {}
    for key, value in row.to_dict().items():
        if _missing(value):
            clean[str(key)] = None
        elif hasattr(value, "item"):
            clean[str(key)] = value.item()
        else:
            clean[str(key)] = value
    return clean


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value)) or str(value).strip().lower() in {"", "nan", "none"}
    except (TypeError, ValueError):
        return False


def _insufficient(left: str, right: str, size: int, reason: str) -> dict[str, Any]:
    return {
        "columns": [left, right],
        "method": "sample_check",
        "sample_size": int(size),
        "status": "not_analyzable",
        "conclusion": reason,
        "warnings": [reason],
    }


def _correlation_conclusion(value: float, p_value: float, alpha: float) -> str:
    strength = "弱" if abs(value) < 0.3 else "中等" if abs(value) < 0.7 else "强"
    direction = "正" if value > 0 else "负"
    significance = "达到" if p_value < alpha else "未达到"
    return f"Pearson r={value:.4f}，呈{strength}{direction}相关，{significance}统计显著。"


def _round(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 6) if math.isfinite(number) else None
