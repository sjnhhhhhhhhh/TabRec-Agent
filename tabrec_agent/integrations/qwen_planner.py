from __future__ import annotations

import json
import ast
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tabrec_agent.header_quality import header_warning
from tabrec_agent.deadline import DeadlineExceeded, bounded_timeout, remaining_seconds
from tabrec_agent.metrics import ensure_llm_call_budget, record_llm_call
from tabrec_agent.planner_skill import load_planner_execution_strategy_skill
from tabrec_agent.schemas import (
    DataFrameSelectStep,
    IterativeTaskPlan,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    RetrievalHit,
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
    retrieval_hits: list[RetrievalHit] | None = None,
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
        retrieval_hits=retrieval_hits or [],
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
                    "Never calculate values yourself. Write every human-facing "
                    "question and reason in concise Chinese."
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
        "source_candidate_table_ids",
        "analysis_columns",
        "answer_columns",
        "dataframe_steps",
    ):
        if raw_plan.get(field) is None:
            raw_plan[field] = []
    raw_group_by = raw_plan.get("group_by")
    if isinstance(raw_group_by, list):
        # QuerySpec's simple structured path supports one group key. Models
        # sometimes copy DataFrameAggregateStep's list-shaped group_by here.
        raw_plan["group_by"] = (
            str(raw_group_by[0]).strip()
            if len(raw_group_by) == 1 and str(raw_group_by[0]).strip()
            else None
        )
    if raw_plan.get("execution_strategy") == "pandas_sandbox" or str(
        raw_plan.get("pandas_code") or ""
    ).strip():
        # The execution substrates are mutually exclusive. Models sometimes
        # populate both branches despite the skill; discard the inactive branch
        # before discriminated-union validation.
        raw_plan["dataframe_steps"] = []
    else:
        _recover_period_plan_fields(raw_plan)
        raw_plan["dataframe_steps"] = _normalize_raw_dataframe_steps(
            raw_plan.get("dataframe_steps"),
            aggregation=str(raw_plan.get("aggregation") or "none"),
        )
    raw_plan["source_candidate_table_ids"] = _normalize_source_candidate_ids(
        raw_plan.get("source_candidate_table_ids"),
        tables,
    )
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
        "execution_strategy": "structured",
        "pandas_code": "",
        "significance_level": 0.05,
        "reason": "",
        "source_action": "use_table",
        "source_question": "",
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


_PROVINCE_ALIASES = {
    "北京": "北京市", "北京市": "北京市",
    "天津": "天津市", "天津市": "天津市",
    "上海": "上海市", "上海市": "上海市",
    "重庆": "重庆市", "重庆市": "重庆市",
    "河北": "河北省", "河北省": "河北省",
    "山西": "山西省", "山西省": "山西省",
    "辽宁": "辽宁省", "辽宁省": "辽宁省",
    "吉林": "吉林省", "吉林省": "吉林省",
    "黑龙江": "黑龙江省", "黑龙江省": "黑龙江省",
    "江苏": "江苏省", "江苏省": "江苏省",
    "浙江": "浙江省", "浙江省": "浙江省",
    "安徽": "安徽省", "安徽省": "安徽省",
    "福建": "福建省", "福建省": "福建省",
    "江西": "江西省", "江西省": "江西省",
    "山东": "山东省", "山东省": "山东省",
    "河南": "河南省", "河南省": "河南省",
    "湖北": "湖北省", "湖北省": "湖北省",
    "湖南": "湖南省", "湖南省": "湖南省",
    "广东": "广东省", "广东省": "广东省",
    "海南": "海南省", "海南省": "海南省",
    "四川": "四川省", "四川省": "四川省",
    "贵州": "贵州省", "贵州省": "贵州省",
    "云南": "云南省", "云南省": "云南省",
    "陕西": "陕西省", "陕西省": "陕西省",
    "甘肃": "甘肃省", "甘肃省": "甘肃省",
    "青海": "青海省", "青海省": "青海省",
    "台湾": "台湾省", "台湾省": "台湾省",
    "内蒙古": "内蒙古自治区", "内蒙古自治区": "内蒙古自治区",
    "广西": "广西壮族自治区", "广西壮族自治区": "广西壮族自治区",
    "西藏": "西藏自治区", "西藏自治区": "西藏自治区",
    "宁夏": "宁夏回族自治区", "宁夏回族自治区": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区", "新疆维吾尔自治区": "新疆维吾尔自治区",
    "香港": "香港特别行政区", "香港特别行政区": "香港特别行政区",
    "澳门": "澳门特别行政区", "澳门特别行政区": "澳门特别行政区",
}

# Administrative geography is deterministic reference data, not a task-routing
# heuristic. Resolve explicit place names locally and reserve the model for
# landmark names that contain no usable location text.
_LOCATION_TO_PROVINCE = {
    "上海普陀区": "上海市",
    "北京": "北京市", "天津": "天津市", "上海": "上海市", "重庆": "重庆市",
    "石家庄": "河北省", "太原": "山西省", "沈阳": "辽宁省", "长春": "吉林省",
    "哈尔滨": "黑龙江省", "南京": "江苏省", "江阴": "江苏省",
    "杭州": "浙江省", "温州": "浙江省", "合肥": "安徽省", "福州": "福建省",
    "南昌": "江西省", "济南": "山东省", "郑州": "河南省", "武汉": "湖北省",
    "长沙": "湖南省", "广州": "广东省", "深圳": "广东省", "海口": "海南省",
    "成都": "四川省", "贵阳": "贵州省", "昆明": "云南省", "西安": "陕西省",
    "兰州": "甘肃省", "西宁": "青海省", "呼和浩特": "内蒙古自治区",
    "南宁": "广西壮族自治区", "柳州": "广西壮族自治区",
    "拉萨": "西藏自治区", "银川": "宁夏回族自治区",
    "乌鲁木齐": "新疆维吾尔自治区", "香港": "香港特别行政区",
    "澳门": "澳门特别行政区",
}


def derive_dimension_values(
    *,
    user_query: str,
    source_column: str,
    target_dimension: str,
    items: list[dict[str, Any]],
    config: MainAgentConfig,
) -> list[dict[str, Any]]:
    """Derive one semantic dimension while retaining per-row provenance."""

    payload = [
        {
            "id": int(item["id"]),
            "source_value": str(item.get("source_value") or "")[:500],
        }
        for item in items
    ]
    is_province = target_dimension == "省份"
    explicit: dict[int, dict[str, Any]] = {}
    unresolved_payload: list[dict[str, Any]] = []
    ordered_locations = (
        sorted(_LOCATION_TO_PROVINCE, key=len, reverse=True) if is_province else []
    )
    for item in payload:
        mention = next(
            (location for location in ordered_locations if location in item["source_value"]),
            "",
        )
        if mention:
            explicit[item["id"]] = {
                "id": item["id"],
                "source_value": item["source_value"],
                "location_mention": mention,
                "normalized_value": _LOCATION_TO_PROVINCE[mention],
                "basis": "source_text",
                "confidence": 0.99,
                "reason": f"名称中显式包含{mention}",
            }
        else:
            unresolved_payload.append(item)

    returned: list[dict[str, Any]] = []
    if unresolved_payload:
        province_rules = """
The requested target is a Chinese province-level administrative division.
- Extract the real location clue. Parentheses may contain an alias rather than a location.
- Normalize cities and districts to their province-level division.
- A well-known landmark may use reliable model knowledge with basis=landmark_knowledge.
- Never return a city, district, building, or company as a province.
""" if is_province else """
Derive the requested semantic dimension conservatively from each source value.
- Use only the source text and stable common knowledge needed for normalization.
- Do not invent a value when the source does not support it.
- Keep the granularity consistent across all rows.
"""
        prompt = f"""
Derive one semantic dimension for every source row. This is a read-only semantic
enrichment step in a longer spreadsheet task.

User goal: {user_query}
Source column: {source_column}
Target dimension: {target_dimension}

Target-specific policy:
{province_rules}

General rules:
1. Return exactly one row for every input id, in the same order.
2. If the value cannot be determined reliably, set normalized_value=null and
   basis=unresolved.
3. confidence is between 0 and 1. Keep reasons concise Chinese.

Return JSON only:
{{
  "rows": [
    {{
      "id": 0,
      "source_value": "original value",
      "location_mention": "supporting clue from the source",
      "normalized_value": "normalized target value",
      "basis": "source_text | stable_knowledge | unresolved",
      "confidence": 0.98,
      "reason": "南京为江苏省省会"
    }}
  ]
}}

Input rows:
{json.dumps(unresolved_payload, ensure_ascii=False, indent=2)}
""".strip()
        content = chat_with_qwen(
            [
                {
                    "role": "system",
                    "content": (
                        "You perform conservative spreadsheet semantic enrichment. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            config,
            purpose="derive_dimension",
        )
        raw = _extract_json(content)
        returned = raw.get("rows") if isinstance(raw, dict) else []
    by_id = {
        int(row.get("id")): row
        for row in returned
        if isinstance(row, dict) and str(row.get("id", "")).isdigit()
    }
    derived: list[dict[str, Any]] = []
    for item in payload:
        row = explicit.get(item["id"]) or by_id.get(item["id"], {})
        candidate = str(row.get("normalized_value") or "").strip()
        canonical = _PROVINCE_ALIASES.get(candidate) if is_province else candidate or None
        try:
            confidence = min(1.0, max(0.0, float(row.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        if not canonical:
            confidence = 0.0
        derived.append(
            {
                "id": item["id"],
                "source_value": item["source_value"],
                "location_mention": str(row.get("location_mention") or ""),
                "normalized_value": canonical,
                "basis": str(row.get("basis") or "unresolved"),
                "confidence": round(confidence, 3),
                "reason": str(row.get("reason") or ""),
            }
        )
    return derived


def choose_adaptive_plan_action(
    user_query: str,
    spec: QuerySpec | None,
    task_plan: IterativeTaskPlan,
    tables: list[TableIR],
    observations: list[ToolObservation],
    config: MainAgentConfig,
    repair_feedback: str = "",
) -> dict[str, Any]:
    """Patch a persistent task plan and choose exactly one evidence-backed action."""

    table_summaries = [
        {
            "table_index": index,
            "table_id": table.table_id,
            "workbook": Path(table.workbook_id).name,
            "sheet": table.sheet_name,
            "range": table.cell_range,
            "title": table.title,
            "columns": table.columns,
            "sample_rows": _safe_preview_rows(table.rows, 3),
            "parser_issues": table.metadata.get("parser_issues", []),
        }
        for index, table in enumerate(tables[:8])
    ]
    observation_payload = [
        _main_agent_observation_payload(item) for item in observations[-8:]
    ]
    missing_dimension = bool(
        spec
        and any(
            not passed and "dimension" in str(check_name).lower()
            for check_name, passed in spec.validation_checks.items()
        )
    )
    latest_source_inspection = next(
        (
            item
            for item in reversed(observations)
            if item.tool_name == "inspect_table"
            and item.success
            and bool(item.data.get("source_column"))
            and bool(item.data.get("column_values"))
        ),
        None,
    )
    inspected_source_values = any(
        item.tool_name == "inspect_table"
        and item.success
        and bool(item.data.get("source_column"))
        and bool(item.data.get("column_values"))
        for item in observations
    )
    derived_dimension = any(
        item.tool_name == "derive_dimension" and item.success
        for item in observations
    )
    failed_structured_chart = any(
        item.tool_name == "generate_chart" and not item.success
        for item in observations
    )
    successful_sandbox = any(
        item.tool_name == "run_pandas_sandbox" and item.success
        for item in observations
    )
    latest_derivation = next(
        (
            item
            for item in reversed(observations)
            if item.tool_name == "derive_dimension" and item.success
        ),
        None,
    )
    duplicate_repair = bool(
        re.search(r"重复|去重|duplicate|distinct", repair_feedback, re.I)
    )
    derived_chart_ready = _derived_chart_result_ready(
        observations,
        latest_derivation,
    )
    sandbox_failed_after_derivation = bool(
        latest_derivation
        and any(
            item.tool_name == "run_pandas_sandbox"
            and not item.success
            for item in observations
        )
    )
    if duplicate_repair and latest_derivation:
        execution_gate = (
            "MANDATORY DATA-QUALITY REPAIR: the previous entity count included duplicate "
            f"source rows. Choose run_pandas_sandbox, call drop_duplicates on "
            f"entity key {latest_derivation.data.get('source_column')!r} before grouping, "
            "then return corrected chart-ready count rows."
        )
    elif latest_derivation and spec and spec.operation == "visualize" and not derived_chart_ready:
        source_column = str(latest_derivation.data.get("source_column") or "")
        target_dimension = str(latest_derivation.data.get("target_dimension") or "")
        derived_view = str(latest_derivation.data.get("derived_view") or "")
        repair_clause = (
            " A previous sandbox attempt failed, so fix that code locally; do not switch "
            "to another tool."
            if sandbox_failed_after_derivation
            else ""
        )
        count_clause = (
            f" First call drop_duplicates(subset=[{source_column!r}]) on the derived "
            "frame, then group by the target dimension with groupby.size()."
            if spec.aggregation == "count" and source_column
            else ""
        )
        execution_gate = (
            "MANDATORY DERIVED-VIEW EXECUTION: the requested dimension exists only in "
            f"the derived artifact {derived_view!r}. Choose run_pandas_sandbox now and "
            f"read tables[{derived_view!r}]. Return final chart-ready rows whose x column "
            f"is exactly {target_dimension!r} and whose y column is numeric. Never import "
            "a plotting library and never choose generate_chart: the executor renders "
            "the chart automatically from the returned rows."
            + count_clause
            + repair_clause
        )
    elif failed_structured_chart and successful_sandbox:
        execution_gate = (
            "MANDATORY REPAIR PHASE: structured generate_chart has already failed, "
            "while a Pandas result exists. Do not choose generate_chart again. Choose "
            "run_pandas_sandbox and return corrected final chart-ready rows; the sandbox "
            "executor will create the chart artifact from those rows."
        )
    elif missing_dimension and not inspected_source_values:
        execution_gate = (
            "MANDATORY CURRENT PHASE: the requested grouping/analysis dimension is "
            "absent from the source schema. Choose inspect_table now, select the most "
            "plausible source text column, and request its complete column_values. "
            "Do not write Pandas code or a mapping dictionary yet."
        )
    elif missing_dimension and not derived_dimension:
        execution_gate = (
            "MANDATORY CURRENT PHASE: source values have been inspected and the requested "
            "dimension is still absent. Choose derive_dimension now for the SAME inspected "
            f"source: table_index={latest_source_inspection.data.get('table_index')}, "
            f"source_column={latest_source_inspection.data.get('source_column')!r}. "
            "Semantic enrichment "
            "that needs normalization or stable world knowledge must not be reimplemented "
            "as an ad-hoc Pandas dictionary."
        )
    else:
        count_requirement = (
            " For an entity-count task, explicitly drop duplicates on the real entity "
            "key before groupby.size(); do not count duplicate source rows."
            + (
                f" The inspected source/entity key candidate is "
                f"{latest_derivation.data.get('source_column')!r}."
                if latest_derivation
                else ""
            )
            if spec and spec.aggregation == "count"
            else ""
        )
        execution_gate = (
            "No semantic-derivation precondition is currently blocking execution."
            + count_requirement
            + (
                " A successful derived view already exists; use its exact name from the "
                "observation through tables[\"derived_dimension_N\"]. Do not derive the "
                "same target again unless coverage or provenance failed."
                if derived_dimension
                else ""
            )
        )
    prompt = f"""
You are the adaptive planner for a read-only Excel analysis agent. Work like a
coding agent: preserve the user's goal, accumulate verified facts and artifacts,
and choose exactly ONE next tool action after each observation. Do not replace the
whole plan merely because a new fact appeared. Complete or append the smallest
useful step instead.

The QuerySpec is an optional fast-path suggestion, not a constraint. Never answer
from samples. Inspect or execute against the data.

Available actions:
- inspect_table: inspect parsed columns and optionally every value in one source
  column. args={{"table_index":0,"source_column":"...","purpose":"adaptive_plan"}}
- inspect_region, search_cells, profile_grid, render_region, visual_inspect: inspect
  raw workbook structure when parsed columns are damaged or layout is ambiguous.
- derive_dimension: create a provenance-bearing semantic column that the user needs
  but the source lacks. args={{"table_index":0,"source_column":"...",
  "target_dimension":"..."}}
- run_pandas_sandbox: perform joins, reshaping, deduplication, multi-stage statistics
  and chart-ready aggregation. `pd`, `np`, `math`, `re`, `to_number`,
  `to_numeric_series`, `tables`, and `df` are preloaded. Imports and file/network
  access are forbidden. Parsed tables are table_0, table_1, ...; successful semantic
  derivations are derived_dimension_0, derived_dimension_1, ... . Code must assign
  `result`; assign source rows to `evidence` and preserve lineage when possible.
- execute_table_plan, run_calculation, generate_chart: use only when the QuerySpec is
  already structurally complete.
- ask_clarification: only after reasonable inspection cannot resolve ambiguity.
- finish: only when the requested answer/artifact already exists.

Planning policy:
1. Keep goal immutable. New facts and artifacts are append-only.
2. Inspect before relying on an unknown column or layout.
3. If a requested dimension is absent but inferable from another column, inspect the
   source values, derive the dimension, then use the derived view in Pandas.
4. For entity counts, decide and state the entity key; deduplicate before grouping.
5. A failed action is an observation: add a local repair step, do not erase successful
   work or restart blindly.
6. `add_steps` may contain future steps, but `next_action` executes only one now.
7. Every step needs observable success criteria. Never hard-code the final values.
8. Stable common knowledge needed to normalize a derived dimension is a tool concern;
   do not ask the user to confirm ordinary taxonomy or administrative geography when
   derive_dimension can resolve it with provenance and confidence.

Current execution gate (must follow):
{execution_gate}

Return JSON only:
{{
  "result_contract": "what a correct final result must contain",
  "new_facts": ["verified fact"],
  "complete_steps": ["existing_step_id"],
  "add_steps": [
    {{"step_id":"unique_id","description":"...","action_type":"tool_name",
      "args":{{}},"depends_on":[],"success_criteria":["..."]}}
  ],
  "status": "active | completed | blocked",
  "next_action": {{"step_id":"step being executed","tool_name":"...",
    "rationale":"...","args":{{}}}}
}}

User goal:
{user_query}

Persistent task plan:
{json.dumps(task_plan.model_dump(), ensure_ascii=False, default=str, indent=2)}

Suggested QuerySpec:
{json.dumps(spec.model_dump() if spec else None, ensure_ascii=False, default=str, indent=2)}

Candidate tables:
{json.dumps(table_summaries, ensure_ascii=False, default=str, indent=2)}

Recent observations:
{json.dumps(observation_payload, ensure_ascii=False, default=str, indent=2)}

Output-review feedback:
{repair_feedback or "(none)"}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "Maintain an append-only spreadsheet task plan and choose one "
                    "safe next action. Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        config,
        purpose="adaptive_plan_action",
    )
    raw = _extract_json(content)
    if not isinstance(raw, dict) or not isinstance(raw.get("next_action"), dict):
        raise ValueError("Adaptive planner did not return next_action")
    action = raw["next_action"]
    allowed = {
        "inspect_table", "inspect_region", "search_cells", "profile_grid",
        "render_region", "visual_inspect", "derive_dimension",
        "execute_table_plan", "run_calculation", "run_pandas_sandbox",
        "generate_chart", "ask_clarification", "finish",
    }
    if action.get("tool_name") not in allowed:
        raise ValueError(f"Unsupported adaptive action: {action.get('tool_name')}")
    args = action.get("args") if isinstance(action.get("args"), dict) else {}
    if action.get("tool_name") == "run_pandas_sandbox":
        args["code"] = _strip_preloaded_imports(
            _strip_code_fences(str(args.get("code") or ""))
        ).strip()
        if not args["code"]:
            raise ValueError("run_pandas_sandbox requires non-empty code")
    action["args"] = args
    raw["next_action"] = action
    return raw


def _derived_chart_result_ready(
    observations: list[ToolObservation],
    derivation: ToolObservation | None,
) -> bool:
    """Return whether Pandas produced rows that can satisfy a derived chart contract."""

    if derivation is None:
        return False
    target = str(derivation.data.get("target_dimension") or "").strip()
    if not target:
        return False
    for observation in reversed(observations):
        if observation.tool_name != "run_pandas_sandbox" or not observation.success:
            continue
        rows = observation.data.get("result_rows") or []
        if not rows or not all(isinstance(row, dict) and target in row for row in rows):
            continue
        other_columns = {
            key
            for row in rows
            for key, value in row.items()
            if key != target and isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if other_columns:
            return True
    return False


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
            # Shrinks as the run ages, and raises DeadlineExceeded once there is
            # not enough budget left for the call to plausibly succeed.
            call_timeout = bounded_timeout(float(config.planner_timeout_seconds))
            with urlopen(request, timeout=call_timeout) as response:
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
                    cached_tokens=_usage_int(
                        usage.get("prompt_tokens_details")
                        if isinstance(usage.get("prompt_tokens_details"), dict)
                        else {},
                        "cached_tokens",
                    ),
                    attempts=attempt + 1,
                    success=True,
                )
                return str(data["choices"][0]["message"]["content"])
        except DeadlineExceeded:
            # Subclasses TimeoutError, so it must be caught ahead of the retry
            # branch below: retrying a run that is already out of budget only
            # burns the caller's remaining patience.
            record_llm_call(
                purpose=purpose,
                provider="dashscope",
                model=str(payload.get("model") or ""),
                elapsed_ms=int((time.monotonic() - started_at) * 1000),
                attempts=attempt + 1,
                success=False,
            )
            raise
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Qwen planner HTTP {error.code}: {body[:500]}")
            if error.code not in {408, 429, 500, 502, 503, 504}:
                raise last_error
        except (URLError, TimeoutError, KeyError, ValueError) as error:
            last_error = error
        if attempt + 1 < attempts:
            backoff = 0.6 * (2**attempt)
            remaining = remaining_seconds()
            if remaining is not None:
                # Sleeping past the deadline wastes the budget the retry needs.
                backoff = min(backoff, max(0.0, remaining))
            time.sleep(backoff)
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
    retrieval_hits: list[RetrievalHit] | None = None,
) -> str:
    execution_strategy_skill = load_planner_execution_strategy_skill()
    cards_by_id = {card.table_id: card for card in cards}
    hits_by_id = {hit.table_id: hit for hit in retrieval_hits or []}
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
                # Without this the planner has no signal that its column names
                # may be wrong, and commits to a plan that cannot execute.
                "header_warning": header_warning(table) or None,
                "preview_rows": _safe_preview_rows(table.rows, limit=3),
                "retrieval_score": (
                    hits_by_id[table.table_id].score
                    if table.table_id in hits_by_id
                    else None
                ),
                "retrieval_reason": (
                    hits_by_id[table.table_id].reason
                    if table.table_id in hits_by_id
                    else None
                ),
                "retrieval_summary": _compact_retrieval_summary(card.summary)
                if card
                else "",
            }
        )

    schema = {
        "operation": "lookup | calculate | visualize | compare | summarize | analyze | clarify",
        "target_table_index": 0,
        "target_table_indices": [0],
        "source_action": (
            "use_table | explore_table | ask_user_select_table | clarify_query"
        ),
        "source_question": "",
        "source_candidate_table_ids": [],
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
        "dataframe_steps": [
            {
                "type": "derive",
                "output_column": "new derived column name",
                "operator": (
                    "eq | ne | gt | gte | lt | lte | contains | add | subtract | "
                    "multiply | divide | is_null | not_null"
                ),
                "left_column": "exact source column",
                "right_column": "exact source column or null",
                "value": "scalar alternative to right_column or null",
                "normalize": "auto | text | number | date | exact",
            },
            {
                "type": "filter",
                "column": "source or derived column",
                "operator": (
                    "eq | ne | gt | gte | lt | lte | contains | in | truthy | falsy"
                ),
                "right_column": "exact source column or null",
                "value": "scalar/list alternative to right_column or null",
                "normalize": "auto | text | number | date | exact",
            },
            {
                "type": "rank",
                "by": "exact source or derived column",
                "order": "asc | desc",
                "limit": 1,
                "keep_ties": True,
                "normalize": "auto | text | number | date | exact",
            },
            {
                "type": "aggregate",
                "group_by": [],
                "metrics": [
                    {
                        "name": "human-facing metric name",
                        "operator": "count | sum | mean | min | max | nunique",
                        "column": "source/derived column or null for row count",
                        "unit": "number | count | ratio | percent",
                    }
                ],
            },
            {
                "type": "select",
                "columns": ["entity column", "comparison value column"],
                "distinct": True,
                "limit": 20,
            },
        ],
        "execution_strategy": "structured | pandas_sandbox",
        "pandas_code": "",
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
            "This is a calculation task. For one ordinary aggregation, set "
            "value_column, aggregation, grouping, sorting and limit explicitly. "
            "After the execution strategy skill selects structured execution, "
            "row-wise comparisons, derived columns, several related metrics, or "
            "grouped accuracy/error rates can use dataframe_steps. Never invent a "
            "step operator to force a task into that protocol. Highest/lowest "
            "requests must identify the corresponding row, not only return a scalar."
        ),
        "visualize": (
            "This is a visualization task. Set chart_type, x_column, y_column, "
            "chart_title, x_axis_label and y_axis_label. The axis semantics must "
            "directly match the user's requested dimensions and metric. For a "
            "grouped row count, set aggregation=count, group_by/x_column to the "
            "real category column, and leave y_column/value_column empty; never "
            "sum an unrelated numeric field and relabel it as a count."
        ),
        "compare": (
            "This is a comparison task. First follow the execution strategy skill. "
            "If it selects structured execution, an extreme value can use optional "
            "filter -> rank(keep_ties=true) -> select(entity and value); two named "
            "candidates can use filter(operator=in) -> rank -> select; and a row-wise "
            "column comparison can use derive -> filter -> select. Never invent a "
            "step operator. For a numeric difference/growth/ratio between two "
            "periods or two named entities, use the legacy period fields only when "
            "they faithfully express the required transformation. For 'A比B高百分之多少', "
            "filter the entity column with one in-condition containing A and B, set "
            "x_column to that entity column, value_column to the requested metric, "
            "aggregation=growth, baseline_period=B, and target_period=A."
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

Execution strategy skill:
<execution_strategy_skill>
{execution_strategy_skill}
</execution_strategy_skill>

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
   target_period when the question provides them. These fields are comparison
   anchors: they may be calendar periods or labels in x_column, such as two
   people, classes, products, or regions. In "A比B高百分之多少", B is the
   baseline and A is the target; calculate (A-B)/B.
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
15. Decide the data source semantically. Retrieval scores are ranking signals,
    not probabilities and never decide by themselves.
16. Use source_action=use_table when one candidate clearly matches the user's
    entities, requested fields and task. Put the chosen table in
    target_table_index/target_table_indices.
17. Use source_action=explore_table only when the compact metadata is insufficient
    but inspecting one likely candidate can resolve the uncertainty.
18. Use source_action=ask_user_select_table only when two or more candidates remain
    materially plausible, selecting the wrong source could change the answer, and
    the user's wording does not distinguish them. Put only those table IDs in
    source_candidate_table_ids and write one concise Chinese source_question.
    source_candidate_table_ids must contain the candidates' string table_id values,
    never numeric candidate indices.
    A common case is near-duplicate workbooks for different years, editions,
    departments or scenarios with overlapping schemas. If the query omits that
    distinguishing scope, do not infer it from retrieval rank or silently choose
    the newest-looking candidate: ask the user.
19. Use source_action=clarify_query when the missing information is a business
    constraint such as year, metric or scope, or when none of the candidates is
    sufficiently relevant. Put the clarification in source_question and
    answer_instruction. Do not offer irrelevant tables.
20. If a previous user_table_selection observation exists, honor it, set
    source_action=use_table, and target exactly the selected table. Never ask the
    same source question again.
21. If an inspect_table observation already contains the requested source's full
    columns and sample rows, use that evidence now. After one source_decision
    inspection, source_action must be use_table, ask_user_select_table or
    clarify_query. Never request another source exploration.
22. Do not ask merely because multiple tables exist. If one table uniquely contains
    the requested entity and fields, use it. If the task explicitly requests a
    comparison across periods or the candidates contain complementary rows needed
    together, use combine_mode=union instead of asking which one to discard.
23. Follow the execution strategy skill. Decide from the required semantic
    transformation chain and the available substrate capabilities, not from
    keywords, task length, row count, or a hard-coded complexity score.
24. For pandas_sandbox, provide plain Python in pandas_code without Markdown
    fences. pandas is preloaded as pd, numpy as np, selected DataFrames are in
    tables["table_0"], tables["table_1"], ... and df aliases table_0. Imports,
    file/network I/O, eval/query and workbook modification are forbidden. The
    script must assign the final DataFrame/Series/scalar/list/dict to result and
    should assign source rows to evidence. Keep source metadata columns
    _source_table_id, 来源工作簿, 来源工作表 and 来源行 when possible.
25. To calculate test accuracy when the table contains expected and actual result
    columns, derive is_correct with operator=eq and normalize=auto, then aggregate:
    row count, sum(is_correct), and mean(is_correct) with unit=percent. Derive
    is_error with operator=ne when error count/rate is also requested.
26. When the same calculation must cover compatible worksheets, include all of
    them in target_table_indices and set combine_mode=union. Every source column
    used by dataframe_steps must exist in every selected worksheet.
27. Compare tasks must return the entity columns together with the compared value;
    never return only a scalar when the user asks who/which/when. rank with
    keep_ties=true preserves every tied winner at the cutoff.
28. For highest/latest use rank order=desc; for lowest/earliest use asc. Set
    normalize=number for quantities and percentages, date for dates, text for
    lexical codes/specifications, and auto only when the type is genuinely clear.
29. To compare two columns in each row, derive a boolean with the requested
    operator, filter that derived column with operator=truthy, then select the
    entity and both original value columns.
30. For two named rows, represent the alternatives in one filter step using
    operator=in and a value list. Do not emit two AND filters for the same entity
    column.
31. A requested grouping dimension must be supported by a real source column.
    If the user asks for province-level counts but the source has no province
    field, use operation=clarify and explain that province cannot be verified.
    Never substitute project names, cities or districts for provinces, and never
    relabel a different axis as province.

Source decision examples:
- Query "A 项目的收入是多少？" with otherwise equivalent 2023 and 2024 editions:
  ask_user_select_table, because the missing year changes the answer.
- Query "比较 A 项目 2023 和 2024 年收入": use both tables with union.
- Query "2024 年 A 项目的收入是多少？": use the uniquely matching 2024 table.
- One candidate contains 项目/收入 and another unrelated candidate lacks 收入:
  use the first table even when their retrieval scores are close.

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


def _compact_retrieval_summary(summary: str, limit: int = 520) -> str:
    if not summary:
        return ""
    lines = [line.strip() for line in summary.splitlines() if line.strip()]
    preferred = [
        line
        for line in lines
        if line.startswith(
            (
                "Workbook:",
                "Sheet:",
                "Table title",
                "Column schema:",
                "Row ",
            )
        )
    ]
    text = "\n".join(preferred[:7] or lines[:7])
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _normalize_source_candidate_ids(
    values: Any,
    tables: list[TableIR],
) -> list[str]:
    if not isinstance(values, list):
        return []
    normalized: list[str] = []
    for value in values:
        if isinstance(value, int) and 0 <= value < len(tables):
            normalized.append(tables[value].table_id)
        elif isinstance(value, str) and value:
            normalized.append(value)
    return list(dict.fromkeys(normalized))


def _column_hints(table: TableIR) -> list[dict[str, Any]]:
    hints = []
    for column in table.columns:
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
            "columns": table.columns,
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
- execute_table_plan, run_calculation, generate_chart: execute the current valid structured plan
- run_pandas_sandbox: execute the current validated pandas_code for a complex plan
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
        "run_pandas_sandbox",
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


def choose_main_agent_action(
    user_query: str,
    spec: QuerySpec | None,
    tables: list[TableIR],
    observations: list[ToolObservation],
    config: MainAgentConfig,
    repair_feedback: str = "",
) -> ReActAction:
    """Let the main agent choose between the fast plan and raw workbook tools."""

    table_summaries = [
        {
            "table_index": index,
            "table_id": table.table_id,
            "workbook": Path(table.workbook_id).name,
            "sheet": table.sheet_name,
            "range": table.cell_range,
            "title": table.title,
            "columns": table.columns,
            "sample_rows": _safe_preview_rows(table.rows, 3),
            "parser_issues": table.metadata.get("parser_issues", []),
        }
        for index, table in enumerate(tables[:8])
    ]
    observation_payload = [
        _main_agent_observation_payload(item)
        for item in observations[-6:]
    ]
    raw_views = [
        {
            "wide": item.data.get("sandbox_views", {}).get("wide"),
            "long": item.data.get("sandbox_views", {}).get("long"),
            "table_index": item.data.get("table_index"),
            "sheet": item.data.get("sheet"),
            "range": item.data.get("range"),
        }
        for item in observations
        if item.tool_name == "inspect_region"
        and item.success
        and item.data.get("sandbox_views")
    ]
    failed_generate_chart = any(
        item.tool_name == "generate_chart" and not item.success
        for item in observations
    )
    must_rebuild_chart_in_sandbox = failed_generate_chart and bool(raw_views)
    chart_fallback_instruction = (
        "MANDATORY: generate_chart already failed with the structured columns. "
        "Do not return generate_chart again. Use run_pandas_sandbox now, read the "
        "available raw view, and return code that produces chart-ready result rows."
        if must_rebuild_chart_in_sandbox
        else ""
    )
    prompt = f"""
You are the main ReAct controller for a read-only Excel analysis agent.
Choose exactly one next action. The current QuerySpec is only a suggested fast
path, never a constraint. Trust tool observations and source workbook cells over
the parsed plan.

Allowed actions:
- inspect_region: read real workbook cells, formulas, merged ranges and axes.
  args={{"table_index":0,"range":"A1:M30"}}; omit range for the bounded used range.
- search_cells: locate literal values. args={{"table_index":-1,"terms":["keyword"]}}
- profile_grid: enumerate a rectangular numeric matrix after its axes are known.
  args={{"table_index":0,"data_range":"B2:M16",
         "row_label_columns":["A"],"column_header_rows":[1],"limit":10}}
- render_region: render a difficult layout after structured inspection.
- visual_inspect: inspect a previously rendered region only when layout semantics
  remain ambiguous.
- execute_table_plan, run_calculation, generate_chart: use the current QuerySpec
  only when its columns, filters and operation are complete and supported.
- run_pandas_sandbox: write a read-only Pandas program yourself.
  args={{"table_indices":[0],"code":"..."}}
- ask_clarification: only when source evidence remains genuinely ambiguous after
  reasonable inspection.

Pandas sandbox contract:
- `pd`, `np`, `math`, `re`, `to_number`, `to_numeric_series`, `tables`, and
  `df` are preloaded. Imports and file/network access are forbidden.
- Parsed candidates selected by table_indices are `table_0`, `table_1`, ...
  and `df` is the first parsed table.
- Every successful inspect_region also exposes a wide coordinate table such as
  `raw_region_0` and a long cell table such as `raw_cells_0`. Use
  `tables["raw_region_0"]` or `tables["raw_cells_0"]`.
- Wide raw tables contain `_excel_row`, Excel-letter columns such as `A`, `B`,
  and source lineage. Long tables contain `_coordinate`, `_excel_column`,
  `value`, and `formula`.
- Code must assign the final answer to `result`; assign supporting source rows
  to `evidence`. Preserve `_source_table_id` and `_source_row` where possible.
- For currency, percentages, units and inconsistent thousands separators,
  prefer `to_numeric_series(frame["column"])` or `to_number(value)` instead of
  writing another ad-hoc parser.

Decision policy:
1. Use a valid simple QuerySpec as the fast path.
2. If a filter returned zero rows, a numeric parser failed, columns are
   placeholders, the workbook has multiple tables/regions, or review rejected
   the answer, do not repeat the same failed action. Inspect real cells.
3. After the layout is understood, prefer one explicit Pandas program over
   repeatedly patching QuerySpec.
4. Never invent a column, unit, row, or business meaning that is absent from the
   source. Do not answer from sample rows yourself; use an execution tool.

{chart_fallback_instruction}

Return JSON only:
{{"tool_name":"...", "rationale":"...", "args":{{...}}}}

User question:
{user_query}

Suggested QuerySpec:
{json.dumps(spec.model_dump() if spec else None, ensure_ascii=False, default=str, indent=2)}

Candidate tables:
{json.dumps(table_summaries, ensure_ascii=False, default=str, indent=2)}

Available raw sandbox views:
{json.dumps(raw_views, ensure_ascii=False, default=str, indent=2)}

Recent observations:
{json.dumps(observation_payload, ensure_ascii=False, default=str, indent=2)}

Output-review feedback:
{repair_feedback or "(none)"}
""".strip()
    content = chat_with_qwen(
        [
            {
                "role": "system",
                "content": (
                    "Choose one safe spreadsheet action. Return strict JSON only. "
                    "Do not calculate the answer in prose."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        config,
        purpose="main_react_action",
    )
    raw = _extract_json(content)
    allowed = {
        "inspect_region",
        "search_cells",
        "profile_grid",
        "render_region",
        "visual_inspect",
        "execute_table_plan",
        "run_calculation",
        "run_pandas_sandbox",
        "generate_chart",
        "ask_clarification",
    }
    tool_name = raw.get("tool_name")
    if must_rebuild_chart_in_sandbox and tool_name != "run_pandas_sandbox":
        retry_prompt = (
            prompt
            + "\n\nYour previous choice repeated or avoided the failed chart path. "
            + "Return run_pandas_sandbox only, with non-empty read-only code in args.code."
        )
        content = chat_with_qwen(
            [
                {
                    "role": "system",
                    "content": (
                        "Repair a failed chart with one Pandas sandbox action. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": retry_prompt},
            ],
            config,
            purpose="main_react_chart_fallback",
        )
        raw = _extract_json(content)
        tool_name = raw.get("tool_name")
    if tool_name not in allowed:
        raise ValueError(f"Unsupported main ReAct action: {tool_name}")
    if must_rebuild_chart_in_sandbox and tool_name != "run_pandas_sandbox":
        raise ValueError(
            "A failed structured chart must be rebuilt with run_pandas_sandbox"
        )
    args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
    if tool_name == "run_pandas_sandbox":
        args["code"] = _strip_preloaded_imports(
            _strip_code_fences(str(args.get("code") or ""))
        ).strip()
        if not args["code"]:
            raise ValueError("run_pandas_sandbox requires non-empty code")
    return ReActAction(
        tool_name=tool_name,
        rationale=str(raw.get("rationale") or "Main-agent evidence-driven action."),
        args=args,
    )


def _main_agent_observation_payload(
    observation: ToolObservation,
) -> dict[str, Any]:
    data = observation.data
    if observation.tool_name == "inspect_table":
        selected = {
            "table_index": data.get("table_index"),
            "table_id": data.get("table_id"),
            "columns": data.get("columns"),
            "sample_rows": data.get("sample_rows"),
            "purpose": data.get("purpose"),
            "source_column": data.get("source_column"),
            "column_values": data.get("column_values"),
        }
        limit = 10_000
    elif observation.tool_name == "derive_dimension":
        selected = {
            "table_index": data.get("table_index"),
            "source_column": data.get("source_column"),
            "target_dimension": data.get("target_dimension"),
            "derived_view": data.get("derived_view"),
            "coverage": data.get("coverage"),
            "unresolved_values": data.get("unresolved_values"),
            "row_count": len(data.get("rows") or []),
        }
        limit = 4_000
    elif observation.tool_name == "inspect_region":
        selected = {
            "table_index": data.get("table_index"),
            "sheet": data.get("sheet"),
            "range": data.get("range"),
            "used_range": data.get("used_range"),
            "sandbox_views": data.get("sandbox_views"),
            "merged_ranges": data.get("merged_ranges"),
            "parser_issues": data.get("parser_issues"),
            "rows": data.get("rows"),
        }
        limit = 12_000
    elif observation.tool_name == "run_pandas_sandbox":
        selected = {
            "operation": data.get("operation"),
            "table_indices": data.get("table_indices"),
            "available_tables": data.get("available_tables"),
            "available_columns": data.get("available_columns"),
            "raw_regions_used": data.get("raw_regions_used"),
            "code_preview": data.get("code_preview"),
            "result_rows": data.get("result_rows"),
            "evidence_rows": data.get("evidence_rows"),
            "error_type": data.get("error_type"),
        }
        limit = 6_000
    else:
        selected = data
        limit = 2_000
    return {
        "tool": observation.tool_name,
        "success": observation.success,
        "message": observation.message[:1_200],
        "data": _truncate_json_value(selected, limit),
    }


def _safe_preview_rows(
    rows: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    return [
        {
            # Never drop columns: a plan built on a partly visible header is a
            # plan built on names that do not mean what the model thinks.
            str(key): _truncate_json_value(value, 180)
            for key, value in row.items()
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
    if (
        plan.operation == "lookup" or plan.dataframe_steps
    ) and len(plan.target_table_indices) > 1:
        plan.combine_mode = "union"
    elif len(plan.target_table_indices) == 1:
        plan.combine_mode = "single"
    table = tables[plan.target_table_index]

    plan.pandas_code = _strip_preloaded_imports(
        _strip_code_fences(plan.pandas_code)
    ).strip()
    if plan.pandas_code:
        plan.execution_strategy = "pandas_sandbox"
    elif plan.execution_strategy == "pandas_sandbox":
        plan.execution_strategy = "structured"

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

    plan.dataframe_steps = _normalize_dataframe_steps(
        plan.dataframe_steps,
        table.columns,
    )
    plan.dataframe_steps = _normalize_rank_modes(
        plan.dataframe_steps,
        table,
    )
    if plan.dataframe_steps and plan.dataframe_steps[-1].type not in {
        "aggregate",
        "select",
    }:
        terminal_columns = plan.answer_columns or [
            column for column in (plan.value_column, plan.metric) if column
        ]
        terminal_columns = list(dict.fromkeys(terminal_columns))
        if terminal_columns:
            plan.dataframe_steps.append(
                DataFrameSelectStep(
                    columns=terminal_columns,
                    limit=plan.limit,
                )
            )

    conditions = []
    for condition in plan.filter_conditions:
        column = _match_column(condition.get("column"), table.columns)
        operator = condition.get("operator", "==")
        if column and operator in {"==", "!=", "contains", ">", ">=", "<", "<=", "in"}:
            conditions.append({**condition, "column": column, "operator": operator})
    plan.filter_conditions = _merge_same_column_equalities(conditions)
    plan.target_table_ids = [
        tables[index].table_id for index in plan.target_table_indices
    ]
    available_ids = {table.table_id for table in tables}
    plan.source_candidate_table_ids = list(
        dict.fromkeys(
            table_id
            for table_id in plan.source_candidate_table_ids
            if table_id in available_ids
        )
    )
    if plan.operation == "visualize":
        plan.output_format = "chart"
    elif plan.operation == "calculate":
        plan.output_format = "number"
    elif plan.operation == "analyze":
        plan.output_format = "analysis"
    plan.limit = min(max(plan.limit, 1), 100)
    return plan


def _strip_code_fences(value: str) -> str:
    text = str(value or "").strip()
    match = re.fullmatch(r"```(?:python)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    return match.group(1).strip() if match else text


def _normalize_raw_dataframe_steps(
    steps: Any,
    *,
    aggregation: str,
) -> list[dict[str, Any]]:
    """Repair harmless schema drift before discriminated-union validation."""

    if aggregation in {"growth", "difference", "ratio"}:
        # These operations use the dedicated period executor. A model-generated
        # aggregate operator such as "difference" is not a valid DataFrame metric.
        return []
    if not isinstance(steps, list):
        return []

    operator_aliases = {
        "==": "eq",
        "!=": "ne",
        ">": "gt",
        ">=": "gte",
        "<": "lt",
        "<=": "lte",
    }
    valid_derive = {
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "add",
        "subtract",
        "multiply",
        "divide",
        "is_null",
        "not_null",
    }
    valid_filter = {
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "in",
        "truthy",
        "falsy",
    }
    valid_aggregate = {"count", "sum", "mean", "min", "max", "nunique"}
    normalized: list[dict[str, Any]] = []
    for raw_step in steps:
        if not isinstance(raw_step, dict):
            continue
        step = dict(raw_step)
        step_type = step.get("type")
        if step_type == "derive":
            operator = operator_aliases.get(step.get("operator"), step.get("operator"))
            if operator not in valid_derive:
                continue
            step["operator"] = operator
        elif step_type == "filter":
            operator = operator_aliases.get(step.get("operator"), step.get("operator"))
            if operator not in valid_filter:
                continue
            step["operator"] = operator
        elif step_type == "aggregate":
            metrics = [
                {**metric, "operator": str(metric.get("operator") or "")}
                for metric in step.get("metrics", [])
                if isinstance(metric, dict)
                and metric.get("operator") in valid_aggregate
            ]
            if not metrics:
                continue
            step["metrics"] = metrics
        elif step_type == "select":
            if step.get("limit") is None:
                step["limit"] = 20
        elif step_type == "rank":
            if step.get("limit") is None:
                step["limit"] = 1
        else:
            continue
        normalized.append(step)
    return normalized


def _recover_period_plan_fields(raw_plan: dict[str, Any]) -> None:
    """Recover columns the model placed inside an unusable period step."""

    if raw_plan.get("aggregation") not in {"growth", "difference", "ratio"}:
        return
    steps = raw_plan.get("dataframe_steps")
    if not isinstance(steps, list):
        steps = []

    if not any(raw_plan.get(field) for field in ("value_column", "y_column", "metric")):
        metric_column = next(
            (
                metric.get("column")
                for step in steps
                if isinstance(step, dict) and step.get("type") == "aggregate"
                for metric in (step.get("metrics") or [])
                if isinstance(metric, dict) and metric.get("column")
            ),
            None,
        )
        if metric_column:
            raw_plan["value_column"] = metric_column

    if not raw_plan.get("x_column"):
        periods = {
            str(value)
            for value in (
                raw_plan.get("baseline_period"),
                raw_plan.get("target_period"),
            )
            if value not in (None, "")
        }
        period_column = next(
            (
                condition.get("column")
                for condition in (raw_plan.get("filter_conditions") or [])
                if isinstance(condition, dict)
                and condition.get("column")
                and periods.intersection(
                    str(value)
                    for value in (
                        condition.get("value")
                        if isinstance(condition.get("value"), list)
                        else [condition.get("value")]
                    )
                )
            ),
            None,
        )
        if period_column:
            raw_plan["x_column"] = period_column


def _strip_preloaded_imports(value: str) -> str:
    """Remove only redundant imports for modules preloaded by the sandbox."""

    text = str(value or "").strip()
    if not text:
        return ""
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError:
        return text
    filtered = []
    for node in tree.body:
        if not isinstance(node, ast.Import):
            filtered.append(node)
            continue
        retained = [
            alias
            for alias in node.names
            if not (
                (alias.name == "pandas" and alias.asname == "pd")
                or (alias.name == "numpy" and alias.asname == "np")
                or alias.name in {"re", "math"}
            )
        ]
        if retained:
            node.names = retained
            filtered.append(node)
    tree.body = filtered
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _merge_same_column_equalities(
    conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert alternative equality filters on one field into one OR-style `in`."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    passthrough: list[dict[str, Any]] = []
    for condition in conditions:
        if condition.get("operator") != "==":
            passthrough.append(condition)
            continue
        key = (
            str(condition.get("column") or ""),
            str(condition.get("match_mode") or "auto"),
        )
        grouped.setdefault(key, []).append(condition)

    merged: list[dict[str, Any]] = []
    for items in grouped.values():
        values = list(
            dict.fromkeys(
                value
                for item in items
                for value in (
                    item.get("value")
                    if isinstance(item.get("value"), list)
                    else [item.get("value")]
                )
            )
        )
        if len(items) == 1 or len(values) <= 1:
            merged.append(items[0])
            continue
        merged.append(
            {
                **items[0],
                "operator": "in",
                "value": values,
            }
        )
    return [*passthrough, *merged]


def _normalize_dataframe_steps(steps: list[Any], columns: list[str]) -> list[Any]:
    available = set(columns)
    normalized_steps = []
    for step in steps:
        if step.type == "derive":
            left = _match_step_column(step.left_column, columns, available)
            right = _match_step_column(step.right_column, columns, available)
            updated = step.model_copy(
                update={
                    "left_column": left or step.left_column,
                    "right_column": right or step.right_column,
                }
            )
            normalized_steps.append(updated)
            available.add(updated.output_column)
            continue

        if step.type == "filter":
            normalized_steps.append(
                step.model_copy(
                    update={
                        "column": (
                            _match_step_column(step.column, columns, available)
                            or step.column
                        ),
                        "right_column": (
                            _match_step_column(
                                step.right_column,
                                columns,
                                available,
                            )
                            or step.right_column
                        ),
                    }
                )
            )
            continue

        if step.type == "rank":
            normalized_steps.append(
                step.model_copy(
                    update={
                        "by": _match_step_column(step.by, columns, available) or step.by
                    }
                )
            )
            continue

        if step.type == "select":
            normalized_steps.append(
                step.model_copy(
                    update={
                        "columns": [
                            _match_step_column(column, columns, available) or column
                            for column in step.columns
                        ]
                    }
                )
            )
            continue

        normalized_steps.append(
            step.model_copy(
                update={
                    "group_by": [
                        _match_step_column(column, columns, available) or column
                        for column in step.group_by
                    ],
                    "metrics": [
                        metric.model_copy(
                            update={
                                "column": (
                                    _match_step_column(
                                        metric.column,
                                        columns,
                                        available,
                                    )
                                    or metric.column
                                )
                            }
                        )
                        for metric in step.metrics
                    ],
                }
            )
        )
    return normalized_steps


def _normalize_rank_modes(steps: list[Any], table: TableIR) -> list[Any]:
    normalized = []
    for step in steps:
        if (
            step.type == "rank"
            and step.normalize in {"auto", "text"}
            and _column_has_numeric_values(table, step.by)
        ):
            step = step.model_copy(update={"normalize": "number"})
        normalized.append(step)
    return normalized


def _column_has_numeric_values(table: TableIR, column: str) -> bool:
    values = [
        row.get(column)
        for row in table.rows[:80]
        if row.get(column) not in (None, "")
    ]
    if not values:
        return False
    numeric_like = sum(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        or bool(re.search(r"[-+]?\d+(?:\.\d+)?", str(value)))
        for value in values
    )
    return numeric_like / len(values) >= 0.6


def _match_step_column(
    candidate: str | None,
    source_columns: list[str],
    available: set[str],
) -> str | None:
    if not candidate:
        return None
    if candidate in available:
        return candidate
    return _match_column(candidate, source_columns)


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
