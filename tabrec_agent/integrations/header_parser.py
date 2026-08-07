from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from tabrec_agent.schemas import MainAgentConfig


# The backend is a ThreadingHTTPServer, so two requests can parse headers at the
# same time. Every read-modify-write of the cache runs under this lock.
_CACHE_LOCK = threading.Lock()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = PROJECT_ROOT / ".tabrec_cache" / "header_plans.json"


def assess_header_parse(
    columns: list[str],
    rows: list[dict[str, Any]],
    raw_rows: list[list[Any]],
    data_start_row: int,
) -> list[str]:
    """Return structural warning codes for a rule-produced table."""

    issues: list[str] = []
    if not columns or not rows:
        issues.append("empty_table")
        return issues

    generic_count = sum(bool(re.fullmatch(r"column_\d+(?:_\d+)?", col)) for col in columns)
    if generic_count / max(len(columns), 1) >= 0.5:
        issues.append("mostly_generic_columns")

    chained = [column for column in columns if len(column.split(" > ")) >= 3]
    if chained and len(chained) / max(len(columns), 1) >= 0.25:
        issues.append("data_rows_folded_into_headers")
    elif any(_header_contains_data_sequence(column) for column in columns):
        issues.append("data_values_in_headers")
    elif any(_looks_like_data_value(column) for column in columns):
        issues.append("data_value_used_as_column_name")

    if _has_later_table_region(raw_rows, data_start_row):
        issues.append("multiple_table_regions")
    elif _blank_row_immediately_after_data_start(raw_rows, data_start_row):
        issues.append("header_continuation_parsed_as_data")
    if _leading_rows_repeat_header_labels(rows):
        issues.append("repeated_header_rows_parsed_as_data")
    return issues


def choose_header_parse_plan(
    *,
    workbook_path: Path,
    sheet: Any,
    raw_rows: list[list[Any]],
    rule_plan: dict[str, Any],
    quality_issues: list[str],
) -> dict[str, Any] | None:
    mode = os.environ.get("TABREC_HEADER_PARSER_MODE", "hybrid").strip().lower()
    if mode in {"rule", "rules", "off", "disabled"}:
        return None
    if mode != "always" and not quality_issues:
        return None

    cache_key = _cache_key(workbook_path, sheet.title)
    cached = _read_cache().get(cache_key)
    if isinstance(cached, dict) and _valid_plan(cached, sheet):
        return {**cached, "source": "llm_cache"}

    try:
        plan = _infer_header_plan_with_model(
            workbook_path=workbook_path,
            sheet=sheet,
            raw_rows=raw_rows,
            rule_plan=rule_plan,
            quality_issues=quality_issues,
        )
    except Exception:
        return None
    if not _valid_plan(plan, sheet):
        return None

    return {**plan, "source": "llm"}


def cache_header_parse_plan(
    workbook_path: Path,
    sheet_name: str,
    plan: dict[str, Any],
) -> None:
    with _CACHE_LOCK:
        cache = _read_cache()
        cache[_cache_key(workbook_path, sheet_name)] = {
            key: value for key, value in plan.items() if key != "source"
        }
        _write_cache(cache)


def discard_header_parse_plan(workbook_path: Path, sheet_name: str) -> None:
    with _CACHE_LOCK:
        cache = _read_cache()
        key = _cache_key(workbook_path, sheet_name)
        if key not in cache:
            return
        del cache[key]
        _write_cache(cache)


def _infer_header_plan_with_model(
    *,
    workbook_path: Path,
    sheet: Any,
    raw_rows: list[list[Any]],
    rule_plan: dict[str, Any],
    quality_issues: list[str],
) -> dict[str, Any]:
    from tabrec_agent.integrations.qwen_planner import chat_with_qwen

    model = os.environ.get("TABREC_HEADER_MODEL", "qwen-turbo")
    config = MainAgentConfig(
        planner_provider="dashscope",
        planner_model=model,
        planner_timeout_seconds=int(os.environ.get("TABREC_HEADER_TIMEOUT", "25")),
        planner_max_retries=0,
    )
    snapshot = _sheet_snapshot(sheet, raw_rows)
    prompt = f"""
Identify the tabular regions and header structure of this Excel worksheet.
Return JSON only. Do not copy, calculate, correct, or invent cell values.

Prefer the reusable detailed data table as primary_region_index. A small KPI or
dashboard block above a larger detail table is not the primary data table. Empty
rows or columns may separate independent regions. Row and column numbers are
1-based absolute worksheet coordinates.

Schema:
{{
  "regions": [
    {{
      "min_row": 1,
      "max_row": 20,
      "min_col": 1,
      "max_col": 8,
      "title_rows": [],
      "header_rows": [1],
      "data_start_row": 2,
      "kind": "detail | summary | options"
    }}
  ],
  "primary_region_index": 0,
  "confidence": 0.0,
  "reason": "short explanation"
}}

Validation requirements:
- Every header row must be inside its region and before data_start_row.
- data_start_row must be inside the region and point to actual records.
- Preserve multi-level headers by returning every header row in top-down order.
- A row containing dates, amounts, IDs, or record values is normally data, not a header.

Workbook: {workbook_path.name}
Worksheet: {sheet.title}
The previous rule parser was rejected for these issues:
{json.dumps(quality_issues, ensure_ascii=False)}
Infer the layout independently from the worksheet coordinates below. Do not reuse
the rejected header rows or data start merely because they were previously chosen.
Worksheet snapshot:
{json.dumps(snapshot, ensure_ascii=False, default=str)}
"""
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": "You are a JSON-only Excel layout parser.",
            },
            {"role": "user", "content": prompt},
        ],
        config,
        model=model,
        temperature=0,
        purpose="header_parse",
    )
    payload = _extract_json(content)
    regions = payload.get("regions") or []
    primary_index = int(payload.get("primary_region_index", 0))
    if not 0 <= primary_index < len(regions):
        raise ValueError("primary_region_index is outside regions")
    primary = dict(regions[primary_index])
    return {
        **primary,
        "regions": regions,
        "primary_region_index": primary_index,
        "confidence": float(payload.get("confidence", 0.0)),
        "reason": str(payload.get("reason", "")),
        "model": model,
    }


def _sheet_snapshot(
    sheet: Any,
    raw_rows: list[list[Any]],
    max_rows: int = 40,
    max_columns: int = 30,
) -> dict[str, Any]:
    from openpyxl.utils import get_column_letter

    rows = []
    for row_number, row in enumerate(raw_rows[:max_rows], start=1):
        cells = {
            get_column_letter(column_number): value
            for column_number, value in enumerate(row[:max_columns], start=1)
            if value not in (None, "")
        }
        if cells:
            rows.append({"row": row_number, "cells": cells})
    return {
        "max_row": sheet.max_row,
        "max_column": sheet.max_column,
        "merged_ranges": [str(value) for value in sheet.merged_cells.ranges],
        "rows": rows,
        "truncated": sheet.max_row > max_rows or sheet.max_column > max_columns,
    }


def _valid_plan(plan: Any, sheet: Any) -> bool:
    if not isinstance(plan, dict):
        return False
    try:
        min_row = int(plan["min_row"])
        max_row = int(plan["max_row"])
        min_col = int(plan["min_col"])
        max_col = int(plan["max_col"])
        data_start = int(plan["data_start_row"])
        header_rows = [int(value) for value in plan["header_rows"]]
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        1 <= min_row <= max_row <= sheet.max_row
        and 1 <= min_col <= max_col <= sheet.max_column
        and min_row <= data_start <= max_row
        and header_rows
        and header_rows == sorted(set(header_rows))
        and header_rows == list(range(header_rows[0], header_rows[-1] + 1))
        and data_start == header_rows[-1] + 1
        and all(min_row <= row < data_start for row in header_rows)
    )


def _header_contains_data_sequence(column: str) -> bool:
    parts = [part.strip() for part in column.split(" > ") if part.strip()]
    return len(parts) >= 2 and sum(_looks_like_data_value(part) for part in parts) >= 2


def _looks_like_data_value(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    text = str(value).strip()
    if not text:
        return False
    if re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", text):
        return True
    if re.fullmatch(r"[￥$¥]?[-+]?\d[\d,]*(?:\.\d+)?%?", text):
        return True
    if re.fullmatch(r"[A-Za-z\u4e00-\u9fff]+(?:[ _-]*[A-Za-z]*)?[-_]\d+", text):
        return True
    return False


def _has_later_table_region(raw_rows: list[list[Any]], data_start_row: int) -> bool:
    for index in range(max(data_start_row, 1), len(raw_rows) - 2):
        if _non_empty_count(raw_rows[index - 1]) != 0:
            continue
        header = raw_rows[index]
        data = raw_rows[index + 1]
        header_values = [value for value in header if value not in (None, "")]
        data_values = [value for value in data if value not in (None, "")]
        if len(header_values) < 3 or len(data_values) < 2:
            continue
        header_text_ratio = sum(not _looks_like_data_value(value) for value in header_values) / len(header_values)
        if header_text_ratio >= 0.7 and any(_looks_like_data_value(value) for value in data_values):
            return True
    return False


def _blank_row_immediately_after_data_start(
    raw_rows: list[list[Any]],
    data_start_row: int,
) -> bool:
    start_index = max(data_start_row - 1, 0)
    for index in range(start_index + 1, min(start_index + 3, len(raw_rows))):
        if _non_empty_count(raw_rows[index]) == 0:
            return True
    return False


def _leading_rows_repeat_header_labels(rows: list[dict[str, Any]]) -> bool:
    if len(rows) < 2:
        return False
    first = [value for value in rows[0].values() if value not in (None, "")]
    second = [value for value in rows[1].values() if value not in (None, "")]
    return len(first) >= 3 and first == second


def _non_empty_count(row: list[Any]) -> int:
    return sum(value not in (None, "") for value in row)


def _cache_key(workbook_path: Path, sheet_name: str) -> str:
    stat = workbook_path.stat()
    seed = f"{workbook_path.resolve()}::{stat.st_mtime_ns}::{stat.st_size}::{sheet_name}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _cache_path() -> Path:
    return Path(os.environ.get("TABREC_HEADER_CACHE", DEFAULT_CACHE_PATH))


def _read_cache() -> dict[str, Any]:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cache(cache: dict[str, Any]) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed ".tmp" name defeats the atomic rename: two threads write the same
    # temporary file and each replaces the other's half-written content.
    handle, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(cache, ensure_ascii=False, indent=2, default=str))
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _extract_json(text: str) -> dict[str, Any]:
    content = text.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content, flags=re.IGNORECASE).strip()
        content = re.sub(r"```$", "", content).strip()
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("header parser response must be an object")
    return value
