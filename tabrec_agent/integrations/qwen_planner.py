from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tabrec_agent.metrics import ensure_llm_call_budget, record_llm_call
from tabrec_agent.schemas import (
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    TableCard,
    TableIR,
    ToolObservation,
)
from tabrec_agent.plan_validation import assess_query_spec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_ENV_FILE = Path(
    "/Users/sjn/Intern/groupWork/MiMoTable-main/MiMoTable-main/.env.local"
)
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def planner_available(config: MainAgentConfig) -> bool:
    if config.planner_provider == "rule":
        return False
    _load_env_files()
    return bool(os.environ.get("DASHSCOPE_API_KEY"))


def plan_query(
    user_query: str,
    tables: list[TableIR],
    cards: list[TableCard],
    config: MainAgentConfig,
    operation_hint: str | None = None,
    observations: list[ToolObservation] | None = None,
    repair_feedback: str = "",
) -> QuerySpec:
    """Ask qwen-plus for one bounded, task-specific spreadsheet plan."""

    _load_env_files()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")

    prompt = _build_prompt(
        user_query,
        tables,
        cards,
        operation_hint=operation_hint,
        observations=observations or [],
        repair_feedback=repair_feedback,
    )
    model = os.environ.get("TABREC_PLANNER_MODEL", config.planner_model)
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "You are TabRec's precise JSON-only spreadsheet planner. "
                    "Never calculate values yourself."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        config,
        model=model,
        purpose="planner",
    )
    raw_plan = _extract_json(content)
    for field in (
        "filter_conditions",
        "target_table_ids",
        "target_table_indices",
        "analysis_columns",
        "answer_columns",
    ):
        if raw_plan.get(field) is None:
            raw_plan[field] = []
    if raw_plan.get("limit") is None:
        raw_plan["limit"] = 20
    if raw_plan.get("confidence") is None:
        raw_plan["confidence"] = 0.0
    nullable_defaults = {
        "aggregation": "none",
        "sort_order": "desc",
        "chart_type": "bar",
        "output_format": "text",
        "target_table_index": 0,
        "answer_instruction": "",
        "analysis_type": "auto",
        "significance_level": 0.05,
        "reason": "",
    }
    for field, default in nullable_defaults.items():
        if raw_plan.get(field) is None:
            raw_plan[field] = default
    raw_plan["planner"] = f"dashscope:{model}"
    normalized = _normalize_plan(
        QuerySpec.model_validate(raw_plan),
        tables,
        user_query=user_query,
    )
    return assess_query_spec(user_query, normalized, tables)


def chat_with_qwen(
    messages: list[dict[str, Any]],
    config: MainAgentConfig,
    model: str | None = None,
    temperature: float = 0,
    purpose: str = "unspecified",
) -> str:
    _load_env_files()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")
    payload = {
        "model": model or os.environ.get("TABREC_PLANNER_MODEL", config.planner_model),
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "_metrics_purpose": purpose,
    }
    return _chat_completion(payload, api_key, config)


def _chat_completion(
    payload: dict[str, Any],
    api_key: str,
    config: MainAgentConfig,
) -> str:
    ensure_llm_call_budget(config.llm_max_calls_per_run)
    base_url = os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    purpose = str(payload.get("_metrics_purpose") or "unspecified")
    request_payload = {
        key: value for key, value in payload.items() if not key.startswith("_metrics_")
    }
    request = Request(
        f"{base_url}/chat/completions",
        data=json.dumps(request_payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_error: Exception | None = None
    attempts = max(1, config.planner_max_retries + 1)
    started_at = time.monotonic()
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=config.planner_timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                prompt_tokens = _usage_int(usage, "prompt_tokens", "input_tokens")
                completion_tokens = _usage_int(
                    usage,
                    "completion_tokens",
                    "output_tokens",
                )
                record_llm_call(
                    purpose=purpose,
                    provider="dashscope",
                    model=str(payload.get("model") or ""),
                    elapsed_ms=int((time.monotonic() - started_at) * 1000),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=_usage_int(usage, "total_tokens")
                    or prompt_tokens + completion_tokens,
                    attempts=attempt + 1,
                    success=True,
                )
                return str(data["choices"][0]["message"]["content"])
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Qwen planner HTTP {error.code}: {body[:500]}")
            if error.code not in {408, 429, 500, 502, 503, 504}:
                raise last_error
        except (URLError, TimeoutError, KeyError, ValueError) as error:
            last_error = error
        if attempt + 1 < attempts:
            time.sleep(0.6 * (2**attempt))
    record_llm_call(
        purpose=purpose,
        provider="dashscope",
        model=str(payload.get("model") or ""),
        elapsed_ms=int((time.monotonic() - started_at) * 1000),
        attempts=attempts,
        success=False,
    )
    raise RuntimeError(f"Qwen planner request failed: {last_error}")


def _usage_int(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        try:
            if value is not None:
                return max(0, int(value))
        except (TypeError, ValueError):
            continue
    return 0


def _build_prompt(
    user_query: str,
    tables: list[TableIR],
    cards: list[TableCard],
    operation_hint: str | None,
    observations: list[ToolObservation],
    repair_feedback: str,
) -> str:
    cards_by_id = {card.table_id: card for card in cards}
    candidates = []
    for index, table in enumerate(tables[:8]):
        card = cards_by_id.get(table.table_id)
        candidates.append(
            {
                "table_index": index,
                "table_id": table.table_id,
                "workbook": Path(table.workbook_id).name,
                "sheet": table.sheet_name,
                "title": table.title,
                "column_count": len(table.columns),
                # Column names are planning facts, not optional row context.
                "columns": table.columns,
                "column_hints": _column_hints(table),
                "preview_rows": _safe_preview_rows(table.rows, limit=3),
                "retrieval_summary": card.summary[:600] if card else "",
            }
        )

    schema = {
        "operation": "lookup | calculate | visualize | compare | summarize | analyze | clarify",
        "target_table_index": 0,
        "target_table_indices": [0],
        "combine_mode": "single | union",
        "x_column": None,
        "y_column": None,
        "value_column": None,
        "answer_columns": [],
        "metric": None,
        "group_by": None,
        "analysis_type": "relationship | summary | auto",
        "analysis_columns": [],
        "analysis_target_column": None,
        "significance_level": 0.05,
        "aggregation": (
            "sum | mean | median | count | max | min | growth | "
            "difference | ratio | none"
        ),
        "filter_conditions": [
            {
                "column": "exact column name",
                "operator": "== | != | contains | > | >= | < | <= | in",
                "value": "scalar or list",
                "match_mode": "exact_text | numeric | date | auto",
            }
        ],
        "sort_by": None,
        "sort_order": "asc | desc",
        "limit": 20,
        "chart_type": "bar | line | scatter | radar | pie | doughnut | table",
        "chart_title": None,
        "x_axis_label": None,
        "y_axis_label": None,
        "target_period": None,
        "baseline_period": None,
        "output_format": "text | number | table | chart",
        "answer_instruction": "",
        "confidence": 0.0,
        "reason": "",
    }
    task_rules = {
        "lookup": (
            "This is a lookup task. Select the exact entity with filters and set "
            "answer_columns to the field or fields the user asks to return. Filter "
            "columns identify rows; answer_columns provide the answer. Do not put a "
            "filter column in answer_columns unless the user explicitly asks to "
            "return that same field. Also set value_column to the first answer "
            "column for backward compatibility."
        ),
        "calculate": (
            "This is a calculation task. Set value_column, aggregation, grouping, "
            "sorting and limit explicitly. Highest/lowest requests must identify "
            "the corresponding row, not only return a scalar."
        ),
        "visualize": (
            "This is a visualization task. Set chart_type, x_column, y_column, "
            "chart_title, x_axis_label and y_axis_label. The axis semantics must "
            "directly match the user's requested dimensions and metric."
        ),
        "compare": (
            "This is a comparison task. Identify comparable categories/tables and "
            "apply the same metric and aggregation to every side."
        ),
        "summarize": (
            "This is a summary task. State the requested focus in answer_instruction "
            "and avoid inventing a metric that is not present."
        ),
        "analyze": (
            "This is an analysis task. Use analysis_type=relationship for questions "
            "about association, correlation, influence or relationships, and list "
            "the exact relevant columns in analysis_columns. Use "
            "analysis_target_column when multiple predictors are being related to "
            "one outcome. Use "
            "analysis_type=summary for table purpose, interpretation and open-ended "
            "analysis questions."
        ),
    }
    operation = operation_hint if operation_hint in task_rules else "lookup"
    observation_payload = [
        {
            "tool": item.tool_name,
            "success": item.success,
            "message": item.message[:500],
            "data": _truncate_json_value(item.data, 1600),
        }
        for item in observations[-5:]
    ]
    return f"""
Plan one read-only {operation} spreadsheet task for deterministic pandas tools.

Task-specific rule:
{task_rules[operation]}

Rules:
1. Return JSON only and follow the schema below.
2. Use column names exactly as listed. Never invent a column.
3. The model plans; pandas performs all filtering, arithmetic, grouping, sorting
   and Top-K. Do not put a calculated answer in answer_instruction.
4. Use filter_conditions for explicit entities, dates, thresholds and ranges.
   Preserve identifier formatting exactly, including parentheses, leading zeros,
   hyphens and currency/date text. Use match_mode=exact_text for identifiers,
   match_mode=date for calendar dates, and match_mode=numeric only for quantities
   or measures.
5. "按/每个/by/per" usually means group_by. "前三/top 3" means limit=3,
   sort_order=desc, and sort_by/value_column should identify the ranking metric.
6. For highest/lowest row selection, use aggregation=max/min or sort+limit.
7. For growth, set aggregation=growth and identify baseline_period and
   target_period when the question provides them.
8. For charts, operation=visualize and provide x_column, y_column/value_column,
   chart_type, chart_title, axis labels, aggregation and grouping when duplicate
   categories may exist.
9. For a lookup across all worksheets/tables, include every applicable table in
   target_table_indices and set combine_mode=union. For cross-table comparison,
   operation=compare and include two or more target_table_indices only when the
   candidates are actually comparable.
10. Conditions are ANDed across different fields. Alternative values for the same
    field must be represented by one condition with a value list; contains or ==
    applies OR across that list. Do not emit several same-field conditions for
    spelling or case variants.
11. If the question's premise conflicts with the visible schema/evidence
    (for example asking for students when rows represent classes or teachers),
    or multiple candidates are similarly plausible and choosing would be
    guesswork, use operation=clarify and put a concise Chinese question in
    answer_instruction.
12. Do not plan edits or modifications to source workbooks.
13. Keep operation={operation} unless the observations prove that the question
    needs clarification.
14. For relationship analysis, never substitute lookup or simple summarization.
    Set operation=analyze, analysis_type=relationship and provide at least two
    exact analysis_columns. For table purpose or open interpretation, use
    operation=analyze and analysis_type=summary.

Schema:
{json.dumps(schema, ensure_ascii=False, indent=2)}

User question:
{user_query}

Candidate tables:
{json.dumps(candidates, ensure_ascii=False, default=str, indent=2)}

Previous tool observations:
{json.dumps(observation_payload, ensure_ascii=False, default=str, indent=2)}

Repair feedback from the output reviewer:
{repair_feedback or "(none)"}
""".strip()


def _column_hints(table: TableIR) -> list[dict[str, Any]]:
    hints = []
    for column in table.columns[:24]:
        values = [
            row.get(column)
            for row in table.rows[:30]
            if row.get(column) not in (None, "")
        ]
        numeric_count = sum(_as_number(value) is not None for value in values)
        hints.append(
            {
                "column": column,
                "numeric_like": numeric_count >= max(1, len(values) // 2),
                "sample_values": [str(value)[:120] for value in values[:3]],
            }
        )
    return hints


def choose_exploration_action(
    user_query: str,
    spec: QuerySpec,
    tables: list[TableIR],
    observations: list[ToolObservation],
    config: MainAgentConfig,
    repair_feedback: str = "",
) -> ReActAction:
    """Choose one observation-driven action inside the bounded exploration loop."""

    table_summaries = [
        {
            "table_index": index,
            "workbook": Path(table.workbook_id).name,
            "sheet": table.sheet_name,
            "title": table.title,
            "columns": table.columns[:24],
            "sample_rows": _safe_preview_rows(table.rows, 2),
        }
        for index, table in enumerate(tables[:8])
    ]
    observation_payload = [
        {
            "tool": item.tool_name,
            "success": item.success,
            "message": item.message[:500],
            "data": _truncate_json_value(item.data, 1400),
        }
        for item in observations[-6:]
    ]
    prompt = f"""
You are controlling a bounded read-only spreadsheet exploration loop.
Choose exactly one next action after reading the previous observations.

Allowed actions:
- inspect_table: inspect one candidate table; args={{"table_index": 0}}
- search_cells: search values in one/all candidates; args={{"table_index": 0 or -1, "terms": ["keyword"]}}
- replan: regenerate QuerySpec using all observations; args={{}}
- profile_table: profile all rows and requested columns; args={{"table_index": 0, "columns": []}}
- analyze_relationship: run a type-aware statistical analysis; args={{"table_index": 0, "columns": ["A", "B"]}}
- build_summary_evidence: build complete summary evidence; args={{"table_index": 0}}
- execute_table_plan, run_calculation, generate_chart: execute the current valid plan
- ask_clarification: only after reasonable exploration cannot resolve ambiguity

Return JSON only:
{{"tool_name": "...", "rationale": "...", "args": {{...}}}}

User question:
{user_query}

Current plan:
{json.dumps(spec.model_dump(), ensure_ascii=False, default=str, indent=2)}

Candidate tables:
{json.dumps(table_summaries, ensure_ascii=False, default=str, indent=2)}

Observations:
{json.dumps(observation_payload, ensure_ascii=False, default=str, indent=2)}

Output-review feedback:
{repair_feedback or "(none)"}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": "Choose one safe spreadsheet tool action and return JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        config,
        purpose="react_action",
    )
    raw = _extract_json(content)
    allowed = {
        "inspect_table",
        "search_cells",
        "replan",
        "execute_table_plan",
        "run_calculation",
        "generate_chart",
        "profile_table",
        "analyze_relationship",
        "build_summary_evidence",
        "ask_clarification",
    }
    tool_name = raw.get("tool_name")
    if tool_name not in allowed:
        raise ValueError(f"Unsupported exploration action: {tool_name}")
    return ReActAction(
        tool_name=tool_name,
        rationale=str(raw.get("rationale") or "Observation-driven exploration."),
        args=raw.get("args") if isinstance(raw.get("args"), dict) else {},
    )


def _safe_preview_rows(
    rows: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    return [
        {
            str(key): _truncate_json_value(value, 180)
            for key, value in list(row.items())[:24]
        }
        for row in rows[:limit]
    ]


def _truncate_json_value(value: Any, limit: int) -> Any:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= limit else text[:limit] + "..."
    text = str(value)
    return value if len(text) <= limit else text[:limit] + "..."


def _normalize_plan(
    plan: QuerySpec,
    tables: list[TableIR],
    *,
    user_query: str = "",
) -> QuerySpec:
    if not tables:
        return plan
    plan.target_table_index = min(max(plan.target_table_index, 0), len(tables) - 1)
    indices = [
        index
        for index in plan.target_table_indices
        if isinstance(index, int) and 0 <= index < len(tables)
    ]
    plan.target_table_indices = list(dict.fromkeys(indices)) or [plan.target_table_index]
    if plan.operation == "lookup" and len(plan.target_table_indices) > 1:
        plan.combine_mode = "union"
    elif len(plan.target_table_indices) == 1:
        plan.combine_mode = "single"
    table = tables[plan.target_table_index]

    for field in (
        "metric",
        "x_column",
        "y_column",
        "value_column",
        "group_by",
        "sort_by",
        "analysis_target_column",
    ):
        setattr(plan, field, _match_column(getattr(plan, field), table.columns))

    plan.answer_columns = list(
        dict.fromkeys(
            matched
            for column in plan.answer_columns
            if (matched := _match_column(column, table.columns))
        )
    )
    if plan.operation == "lookup":
        if not _query_requests_single_or_top_k(user_query):
            plan.limit = 20
        if not plan.answer_columns and plan.value_column:
            plan.answer_columns = [plan.value_column]
        elif plan.answer_columns and not plan.value_column:
            plan.value_column = plan.answer_columns[0]

    plan.analysis_columns = list(
        dict.fromkeys(
            matched
            for column in plan.analysis_columns
            if (matched := _match_column(column, table.columns))
        )
    )

    conditions = []
    for condition in plan.filter_conditions:
        column = _match_column(condition.get("column"), table.columns)
        operator = condition.get("operator", "==")
        if column and operator in {"==", "!=", "contains", ">", ">=", "<", "<=", "in"}:
            conditions.append({**condition, "column": column, "operator": operator})
    plan.filter_conditions = conditions
    plan.target_table_ids = [
        tables[index].table_id for index in plan.target_table_indices
    ]
    if plan.operation == "visualize":
        plan.output_format = "chart"
    elif plan.operation == "calculate":
        plan.output_format = "number"
    elif plan.operation == "analyze":
        plan.output_format = "analysis"
    plan.limit = min(max(plan.limit, 1), 100)
    return plan


def _query_requests_single_or_top_k(query: str) -> bool:
    text = query.strip().lower()
    return bool(
        re.search(r"(?:top\s*\d+|前\s*[一二两三四五六七八九十\d]+(?:名|个|项|条)?)", text)
        or re.search(r"(?:最高|最低|最大|最小|第一名|first\s+place|highest|lowest|maximum|minimum)", text)
    )


def _match_column(candidate: str | None, columns: list[str]) -> str | None:
    if not candidate:
        return None
    if candidate in columns:
        return candidate
    normalized = _normalize_text(candidate)
    exact = [column for column in columns if _normalize_text(column) == normalized]
    if len(exact) == 1:
        return exact[0]
    partial = [
        column
        for column in columns
        if normalized in _normalize_text(column) or _normalize_text(column) in normalized
    ]
    return partial[0] if len(partial) == 1 else None


def _extract_json(text: str) -> dict[str, Any]:
    content = text.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content, flags=re.IGNORECASE).strip()
        content = re.sub(r"```$", "", content).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Qwen planner did not return JSON: {content[:300]}")
        return json.loads(match.group(0))


def _load_env_files() -> None:
    configured = os.environ.get("TABREC_ENV_FILE")
    candidates = [
        Path(configured).expanduser() if configured else None,
        PROJECT_ROOT / ".env.local",
        LEGACY_ENV_FILE,
    ]
    for path in candidates:
        if path is None or not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and value:
                os.environ.setdefault(key, value)


def _normalize_text(value: Any) -> str:
    return re.sub(r"[\s>_\-:/（）()]+", "", str(value)).lower()


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None
