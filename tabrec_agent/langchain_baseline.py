from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from tabrec_agent.deadline import bounded_timeout
from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter
from tabrec_agent.integrations.qwen_planner import DEFAULT_BASE_URL, _load_env_files
from tabrec_agent.analysis_tools import analyze_relationship, build_summary_evidence
from tabrec_agent.charting import chart_data_is_renderable
from tabrec_agent.pandas_sandbox import SandboxValidationError, run_pandas_code
from tabrec_agent.schemas import MainAgentConfig, TableIR
from tabrec_agent.schemas import ExplorationRequest


SYSTEM_PROMPT = """You are TabRec's read-only Excel analysis agent.

You are responsible for the current assignment: inspect the supplied workbooks,
choose tools, observe results and repair local failures. When an outer stage
contract is present, satisfy that stage and report back without abandoning the
overall user goal. There is no separate action-by-action planner inside your loop.

Rules:
1. Keep the user's original goal as the main line. Do not silently replace it with
   an easier question.
2. Inspect the actual workbook data before answering. Samples are clues, not proof.
3. Use run_pandas_analysis for arithmetic, aggregation, comparisons, reshaping,
   joins, rankings, rates and other multi-step reasoning. Never calculate a long
   list of values mentally.
   For a requested time interval, explicitly filter and return both endpoint rows
   before computing a growth rate. Treat the stated year and month as a combined
   condition.
4. A tool failure is an observation. Fix the smallest local problem and continue;
   do not restart successful work.
5. Tables in the sandbox are named table_0, table_1, ... and must be accessed as
   tables["table_0"]. pandas, numpy, math and re are preloaded as pd, np, math and
   re. Imports and file/network access are forbidden. Code must assign `result`;
   assign supporting rows to `evidence` when useful.
6. Inspect raw workbook regions when parsed headers or table orientation look
   damaged. Check all relevant sheets when the question says all worksheets.
7. Return the final answer in the question's language. State the conclusion first,
   then the exact values/formula or reasoning needed to verify it. Do not mention
   tools, prompts, planners or internal state.
8. Do not finish until the requested quantity or conclusion is supported by tool
   output. If the workbook truly lacks required information, explain exactly what
   is missing after reasonable inspection.
9. For statistical relationships, use analyze_relationships so the method matches
   the actual field types. For broad table-purpose or summary questions, use
   summarize_table before composing the answer.
10. If the user requests a chart, first use run_pandas_analysis to produce the exact
    chart-ready rows, then call generate_chart_from_latest_result. Do not claim that
    a chart was generated unless that tool succeeds.
11. Use explore_spreadsheet_structure only when parsed rows and raw-cell inspection
    still cannot explain a damaged, merged or visually encoded layout. It is an
    expensive render/vision subagent, not the first inspection step.
12. When a required grouping dimension is absent but can be conservatively derived
    from a source field (for example, province from a city, district or landmark),
    call derive_semantic_dimension. Do not invent an ad-hoc mapping inside Pandas.
    Inspect its coverage and unresolved values, then analyze the enriched table.
"""


@dataclass
class LangChainAgentRun:
    answer: str
    tables: list[TableIR]
    performance: dict[str, Any]
    route_history: list[str]
    messages: list[Any]
    tool_results: list[dict[str, Any]]
    session_snapshot: dict[str, Any] = field(default_factory=dict)
    continued: bool = False


class ExcelToolSession:
    def __init__(
        self,
        tables: list[TableIR],
        timeout_seconds: float = 8.0,
        *,
        question: str = "",
        config: MainAgentConfig | None = None,
    ) -> None:
        self.tables = tables
        self.timeout_seconds = timeout_seconds
        self.question = question
        self.config = config or MainAgentConfig()
        self.table_records = {}
        for index, table in enumerate(tables):
            data_start = int(table.metadata.get("data_start_row") or 1)
            self.table_records[f"table_{index}"] = [
                {
                    **row,
                    "_source_row": row.get("_source_row", data_start + row_index),
                    "_source_table_id": row.get("_source_table_id", table.table_id),
                }
                for row_index, row in enumerate(table.rows)
            ]
        self.latest_result_rows: list[dict[str, Any]] = []
        self.latest_evidence_rows: list[dict[str, Any]] = []
        self.derived_tables: set[str] = set()

    def snapshot(self) -> dict[str, Any]:
        """Export the mutable state an outer retry must not lose.

        Only tables enriched by derive_dimension are exported; every other table
        is rebuilt identically from TableIR by the next session.
        """
        return {
            "derived_table_records": {
                name: self.table_records[name] for name in sorted(self.derived_tables)
            },
            "latest_result_rows": list(self.latest_result_rows),
            "latest_evidence_rows": list(self.latest_evidence_rows),
        }

    def restore(self, snapshot: dict[str, Any] | None) -> None:
        """Re-apply derived columns and latest rows produced by an earlier round."""
        if not snapshot:
            return
        derived = snapshot.get("derived_table_records") or {}
        for name, records in derived.items():
            if name not in self.table_records or not isinstance(records, list):
                continue
            self.table_records[name] = [
                dict(row) for row in records if isinstance(row, dict)
            ]
            self.derived_tables.add(name)
        self.latest_result_rows = list(snapshot.get("latest_result_rows") or [])
        self.latest_evidence_rows = list(snapshot.get("latest_evidence_rows") or [])

    def manifest(self) -> dict[str, Any]:
        return {
            "table_count": len(self.tables),
            "tables": [
                {
                    "name": f"table_{index}",
                    "workbook": Path(table.workbook_id).name,
                    "sheet": table.sheet_name,
                    "range": table.cell_range,
                    "rows": len(table.rows),
                    "columns": table.columns,
                    "parser_issues": table.metadata.get("parser_issues", []),
                }
                for index, table in enumerate(self.tables)
            ],
        }

    def inspect_table(
        self,
        table_name: str,
        start_row: int = 0,
        limit: int = 20,
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        table = self._table(table_name)
        start = max(0, int(start_row))
        size = max(1, min(int(limit), self.config.tool_preview_max_rows))
        # Columns are never truncated. A partly visible header is exactly what
        # makes an agent plan on names that do not mean what it thinks; row
        # count is the size lever, column count is not negotiable.
        selected = columns or table.columns
        unknown = [column for column in selected if column not in table.columns]
        if unknown:
            return {"success": False, "error": f"Unknown columns: {unknown}"}
        rows = [
            {column: row.get(column) for column in selected}
            for row in table.rows[start : start + size]
        ]
        return {
            "success": True,
            "table": table_name,
            "total_rows": len(table.rows),
            "columns": table.columns,
            "start_row": start,
            "returned_rows": len(rows),
            "rows": rows,
        }

    def inspect_column(
        self,
        table_name: str,
        column: str,
        limit: int = 300,
    ) -> dict[str, Any]:
        table = self._table(table_name)
        if column not in table.columns:
            return {"success": False, "error": f"Unknown column: {column}"}
        values = [row.get(column) for row in table.rows]
        non_empty = [value for value in values if value not in (None, "")]
        unique_values = list(dict.fromkeys(str(value) for value in non_empty))
        numeric = []
        for value in non_empty:
            try:
                numeric.append(float(str(value).replace(",", "").replace("%", "")))
            except (TypeError, ValueError):
                pass
        return {
            "success": True,
            "table": table_name,
            "column": column,
            "row_count": len(values),
            "non_empty_count": len(non_empty),
            "unique_count": len(unique_values),
            "values": [
                {"row": index, "value": value}
                for index, value in enumerate(values[: max(1, min(limit, 1000))])
            ],
            "unique_sample": unique_values[:50],
            "numeric_summary": (
                {
                    "count": len(numeric),
                    "min": min(numeric),
                    "max": max(numeric),
                    "mean": sum(numeric) / len(numeric),
                }
                if numeric
                else None
            ),
        }

    def search_rows(
        self,
        table_name: str,
        query: str,
        columns: list[str] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        table = self._table(table_name)
        selected = columns or table.columns
        unknown = [column for column in selected if column not in table.columns]
        if unknown:
            return {"success": False, "error": f"Unknown columns: {unknown}"}
        needle = str(query).casefold()
        matches = []
        for row_index, row in enumerate(table.rows):
            if any(needle in str(row.get(column, "")).casefold() for column in selected):
                matches.append({"row": row_index, **row})
            if len(matches) >= max(1, min(limit, 100)):
                break
        return {
            "success": True,
            "table": table_name,
            "query": query,
            "matches": matches,
            "returned_rows": len(matches),
        }

    def inspect_raw_region(self, table_name: str, cell_range: str) -> dict[str, Any]:
        table = self._table(table_name)
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(table.workbook_id, read_only=False, data_only=True)
            sheet = workbook[table.sheet_name]
            cells = sheet[cell_range]
            rows = [
                [
                    {"coordinate": cell.coordinate, "value": cell.value}
                    for cell in row
                ]
                for row in cells
            ]
            workbook.close()
        except Exception as error:  # noqa: BLE001
            return {"success": False, "error": f"{type(error).__name__}: {error}"}
        if sum(len(row) for row in rows) > 1200:
            return {
                "success": False,
                "error": "Region exceeds 1200 cells; inspect a smaller range.",
            }
        return {
            "success": True,
            "table": table_name,
            "sheet": table.sheet_name,
            "range": cell_range,
            "rows": rows,
        }

    def run_pandas(self, code: str) -> dict[str, Any]:
        cleaned = _clean_code(code)
        previous_evidence = list(self.latest_evidence_rows)
        try:
            output = run_pandas_code(
                cleaned,
                self.table_records,
                timeout_seconds=self.timeout_seconds,
            )
        except SandboxValidationError as error:
            return {
                "success": False,
                "error_type": "validation",
                "error": str(error),
                "available_tables": list(self.table_records),
            }
        if not output.success:
            return {
                "success": False,
                "error_type": "execution",
                "error": output.error,
                "available_tables": list(self.table_records),
            }
        explicit_evidence = list(output.evidence_rows[:30])
        if explicit_evidence and _has_source_provenance(explicit_evidence):
            evidence_rows = explicit_evidence
            evidence_source = "explicit_source_rows"
        elif previous_evidence and _has_source_provenance(previous_evidence):
            evidence_rows = previous_evidence[:30]
            evidence_source = "previous_tool_lineage"
        else:
            evidence_rows = self._source_evidence_rows(
                limit=self.config.tool_evidence_max_rows
            )
            evidence_source = "source_preview"
        result = {
            "success": True,
            "result_type": output.result_type,
            "result_rows": output.result_rows,
            "evidence_source": evidence_source,
            "evidence_explicitly_provided": output.evidence_provided,
            "truncated": output.truncated,
        }
        if evidence_source == "source_preview":
            # These are the table's first rows, not rows this analysis selected.
            # Returning them as "evidence_rows" invited the agent to treat them
            # as supporting its answer. Name them for what they are.
            result["table_preview_rows"] = evidence_rows
            result["evidence_note"] = (
                "本次执行没有产生可追溯的证据行；下方仅为表格预览，不能作为答案依据。"
                "如需证据，请在代码中显式给 evidence 赋值。"
            )
        else:
            result["evidence_rows"] = evidence_rows
        self.latest_result_rows = list(output.result_rows)
        self.latest_evidence_rows = list(evidence_rows)
        return result

    def _source_evidence_rows(self, limit: int = 30) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for records in self.table_records.values():
            for row in records:
                if not isinstance(row, dict):
                    continue
                rows.append(dict(row))
                if len(rows) >= limit:
                    return rows
        return rows

    def derive_dimension(
        self,
        table_name: str,
        source_column: str,
        target_dimension: str,
    ) -> dict[str, Any]:
        table = self._table(table_name)
        records = self.table_records[table_name]
        if source_column not in table.columns:
            return {
                "success": False,
                "error": f"Unknown source column: {source_column}",
                "available_columns": table.columns,
            }
        if not target_dimension.strip():
            return {"success": False, "error": "target_dimension is required"}

        items = [
            {"id": index, "source_value": row.get(source_column)}
            for index, row in enumerate(records)
            if row.get(source_column) not in (None, "")
        ]
        if not items:
            return {
                "success": False,
                "error": f"Column {source_column} has no non-empty values",
            }
        try:
            from tabrec_agent.integrations.qwen_planner import derive_dimension_values

            derived = derive_dimension_values(
                user_query=self.question,
                source_column=source_column,
                target_dimension=target_dimension,
                items=items,
                config=self.config,
            )
        except Exception as error:  # noqa: BLE001
            return {"success": False, "error": f"{type(error).__name__}: {error}"}

        by_id = {int(item["id"]): item for item in derived}
        data_start = int(table.metadata.get("data_start_row") or 1)
        enriched: list[dict[str, Any]] = []
        evidence_rows: list[dict[str, Any]] = []
        unresolved: list[str] = []
        for index, row in enumerate(records):
            item = by_id.get(index, {})
            value = item.get("normalized_value")
            confidence = float(item.get("confidence") or 0.0)
            accepted = bool(value) and confidence >= 0.65
            enriched.append(
                {
                    **row,
                    target_dimension: value if accepted else None,
                    "派生线索": item.get("location_mention"),
                    "派生依据": item.get("basis"),
                    "派生置信度": confidence,
                    "派生说明": item.get("reason"),
                    "_source_row": data_start + index,
                    "_source_table_id": table.table_id,
                }
            )
            if row.get(source_column) in (None, ""):
                continue
            evidence_rows.append(
                {
                    "_source_row": data_start + index,
                    "_source_table_id": table.table_id,
                    source_column: row.get(source_column),
                    target_dimension: value if accepted else None,
                    "派生线索": item.get("location_mention"),
                    "派生依据": item.get("basis"),
                    "派生置信度": confidence,
                    "派生说明": item.get("reason"),
                }
            )
            if not accepted:
                unresolved.append(str(row.get(source_column)))

        resolved_count = len(items) - len(unresolved)
        coverage = resolved_count / len(items)
        self.table_records[table_name] = enriched
        self.derived_tables.add(table_name)
        self.latest_evidence_rows = evidence_rows[:30]
        return {
            "success": coverage >= 0.8,
            "table": table_name,
            "source_column": source_column,
            "target_dimension": target_dimension,
            "coverage": round(coverage, 4),
            "resolved_count": resolved_count,
            "total_count": len(items),
            "unresolved_values": unresolved,
            "rows": evidence_rows,
            "message": (
                f"Derived {target_dimension} for {resolved_count}/{len(items)} rows "
                f"(coverage={coverage:.1%})."
            ),
        }

    def generate_chart(
        self,
        x_column: str,
        y_column: str,
        chart_type: str = "bar",
        title: str = "",
        x_axis_label: str = "",
        y_axis_label: str = "",
    ) -> dict[str, Any]:
        rows = self.latest_result_rows
        if not rows:
            return {
                "success": False,
                "error": "No Pandas result is available. Run run_pandas_analysis first.",
            }
        allowed = {"bar", "line", "scatter", "radar", "pie", "doughnut"}
        if chart_type not in allowed:
            return {"success": False, "error": f"Unsupported chart type: {chart_type}"}
        chart = {
            "chart_type": chart_type,
            "x_column": x_column,
            "y_column": y_column,
            "x_axis_label": x_axis_label or x_column,
            "y_axis_label": y_axis_label or y_column,
            "title": title or f"{y_column}（按{x_column}）",
            "rows": rows[:30],
            "source": "langchain_react_pandas",
        }
        if not chart_data_is_renderable(chart):
            return {
                "success": False,
                "error": "Latest Pandas result does not contain renderable x/y values.",
                "available_columns": list(rows[0]) if rows else [],
            }
        return {"success": True, **chart}

    def analyze_relationships(
        self,
        table_name: str,
        columns: list[str],
        target_column: str | None = None,
        significance_level: float = 0.05,
    ) -> dict[str, Any]:
        table = self._table(table_name)
        try:
            return {
                "success": True,
                "analysis": analyze_relationship(
                    table,
                    columns,
                    target_column=target_column,
                    significance_level=significance_level,
                ),
            }
        except Exception as error:  # noqa: BLE001
            return {"success": False, "error": f"{type(error).__name__}: {error}"}

    def summarize_table(self, table_name: str) -> dict[str, Any]:
        table = self._table(table_name)
        try:
            return {"success": True, "summary": build_summary_evidence(table)}
        except Exception as error:  # noqa: BLE001
            return {"success": False, "error": f"{type(error).__name__}: {error}"}

    def explore_structure(
        self,
        table_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        indices = table_indices or list(range(min(len(self.tables), 3)))
        selected = [
            self.tables[index]
            for index in indices
            if isinstance(index, int) and 0 <= index < len(self.tables)
        ]
        if not selected:
            return {"success": False, "error": "No valid table indices were selected."}
        try:
            from tabrec_agent.exploration import run_spreadsheet_explorer

            report, observations, errors = run_spreadsheet_explorer(
                ExplorationRequest(
                    user_query=self.question,
                    candidate_tables=selected,
                ),
                self.config,
            )
            return {
                "success": report.status == "resolved",
                "report": report.model_dump(),
                "observations": [item.model_dump() for item in observations],
                "errors": errors,
            }
        except Exception as error:  # noqa: BLE001
            return {"success": False, "error": f"{type(error).__name__}: {error}"}

    def _table(self, table_name: str) -> TableIR:
        match = re.fullmatch(r"table_(\d+)", str(table_name))
        if not match:
            raise ValueError(f"Unknown table handle: {table_name}")
        index = int(match.group(1))
        if index < 0 or index >= len(self.tables):
            raise ValueError(f"Unknown table handle: {table_name}")
        return self.tables[index]


def run_langchain_excel_agent(
    question: str,
    workbook_paths: list[str],
    *,
    config: MainAgentConfig | None = None,
    max_tables: int = 32,
) -> LangChainAgentRun:
    config = config or MainAgentConfig()
    started = time.monotonic()
    retrieval_started = time.monotonic()
    oracle = MiMoRAGAdapter().load_oracle_workbooks(
        question,
        workbook_paths,
        max_tables=max_tables,
    )
    retrieval_ms = int((time.monotonic() - retrieval_started) * 1000)
    run = run_langchain_agent_on_tables(
        question,
        oracle.tables,
        config=config,
    )
    total_ms = int((time.monotonic() - started) * 1000)
    run.performance["total_elapsed_ms"] = total_ms
    run.performance["phase_elapsed_ms"]["retrieval"] = retrieval_ms
    return run


def run_langchain_agent_on_tables(
    question: str,
    tables: list[TableIR],
    *,
    config: MainAgentConfig | None = None,
    context_text: str = "",
    repair_feedback: str = "",
    prior_messages: list[Any] | None = None,
    session_snapshot: dict[str, Any] | None = None,
    stage_instruction: str = "",
) -> LangChainAgentRun:
    """Run the stock LangChain agent over tables already selected by the harness.

    When ``prior_messages`` is supplied the earlier conversation is replayed into
    the agent and only the review feedback is appended, so a retry repairs the
    previous attempt instead of restarting it. ``session_snapshot`` restores the
    tool-side state (derived columns, latest result and evidence rows) that the
    previous round produced.
    """

    config = config or MainAgentConfig()
    started = time.monotonic()
    session = ExcelToolSession(
        tables,
        timeout_seconds=config.pandas_sandbox_timeout_seconds,
        question=question,
        config=config,
    )
    session.restore(session_snapshot)
    tools = _build_tools(session)
    model = _build_model(config)
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
    history = (
        _continuable_history(prior_messages, config)
        if config.react_keep_history_on_retry
        else []
    )
    if history:
        continuation = stage_instruction or _repair_message(repair_feedback)
        agent_input = [*history, HumanMessage(content=continuation)]
    else:
        agent_input = [HumanMessage(content=_task_message(
            question,
            session.manifest(),
            context_text,
            repair_feedback,
            stage_instruction,
        ))]
    agent_started = time.monotonic()
    result = agent.invoke(
        {"messages": agent_input},
        config={"recursion_limit": max(12, config.react_max_steps * 2 + 2)},
    )
    agent_ms = int((time.monotonic() - agent_started) * 1000)
    messages = list(result.get("messages") or [])
    # Everything before this offset was produced by an earlier round; the caller
    # already recorded its observations, tokens and route history.
    new_messages = messages[len(agent_input) :]
    # Only the new round may produce the answer. Falling back to the transcript
    # would resurface the answer the reviewer just rejected.
    answer = _final_ai_text(new_messages)
    route_history = _route_history(new_messages)
    total_ms = int((time.monotonic() - started) * 1000)
    performance = _performance(new_messages, total_ms, 0, agent_ms)
    return LangChainAgentRun(
        answer=answer,
        tables=tables,
        performance=performance,
        route_history=route_history,
        messages=messages,
        tool_results=extract_tool_results(new_messages),
        session_snapshot=session.snapshot(),
        continued=bool(history),
    )


def _task_message(
    question: str,
    manifest: dict[str, Any],
    context_text: str,
    repair_feedback: str,
    stage_instruction: str = "",
) -> str:
    message = (
        f"用户问题：\n{question}\n\n"
        "外层 harness 已经提供以下候选表；不要再次执行知识库召回。"
        "请使用工具读取真实数据后回答。\n"
        + json.dumps(manifest, ensure_ascii=False, default=str)
    )
    if context_text:
        message += "\n\n外层检索上下文（仅作定位提示）：\n" + context_text[:12000]
    if repair_feedback:
        message += (
            "\n\n上一轮输出审查反馈：\n"
            + repair_feedback[:3000]
            + "\n请保留正确工作，只修复反馈指出的问题。"
        )
    if stage_instruction:
        message += "\n\n外层任务计划分配的当前阶段：\n" + stage_instruction
    return message


def _repair_message(repair_feedback: str) -> str:
    return (
        "上一轮输出审查未通过：\n"
        + (repair_feedback or "输出未满足交付契约。")[:3000]
        + "\n\n上面的工具结果、派生列和中间数据仍然有效，可以直接引用。"
        "请只修复反馈指出的问题，不要重跑已经成功的探索步骤，然后给出修正后的最终答案。"
    )


def _continuable_history(
    messages: list[Any] | None,
    config: MainAgentConfig,
) -> list[Any]:
    """Turn a finished run's messages into a replayable prefix for the next run.

    The system prompt is dropped because create_agent injects it again.
    """
    if not messages:
        return []
    kept = [message for message in messages if not isinstance(message, SystemMessage)]
    kept = _compact_tool_messages(kept, config.react_history_tool_content_limit)
    return _trim_history(kept, config.react_history_max_chars)


def _compact_tool_messages(messages: list[Any], content_limit: int) -> list[Any]:
    compacted: list[Any] = []
    for message in messages:
        content = str(message.content)
        if isinstance(message, ToolMessage) and len(content) > content_limit:
            message = message.model_copy(
                update={"content": content[:content_limit] + "…[truncated]"}
            )
        compacted.append(message)
    return compacted


def _trim_history(messages: list[Any], max_chars: int) -> list[Any]:
    """Drop the oldest rounds so a continued run stays inside the token budget.

    A tool call and its results must stay together, so trimming happens at round
    boundaries rather than message boundaries. The opening task message is always
    kept because it carries the question and the table manifest.
    """
    if not messages:
        return []
    head = messages[:1]
    rounds = _tool_rounds(messages[1:])
    budget = max_chars - _message_chars(head)
    kept: list[list[Any]] = []
    for block in reversed(rounds):
        size = _message_chars(block)
        if kept and size > budget:
            break
        budget -= size
        kept.append(block)
    kept.reverse()
    return [*head, *[message for block in kept for message in block]]


def _tool_rounds(messages: list[Any]) -> list[list[Any]]:
    """Group each tool-calling message with the tool results that answer it."""
    rounds: list[list[Any]] = []
    current: list[Any] = []
    for message in messages:
        if isinstance(message, ToolMessage) and current:
            current.append(message)
            continue
        if current:
            rounds.append(current)
        current = [message]
    if current:
        rounds.append(current)
    return rounds


def _message_chars(messages: list[Any]) -> int:
    return sum(len(str(message.content)) for message in messages)


def _build_tools(session: ExcelToolSession) -> list[Any]:
    @tool
    def list_tables() -> str:
        """List every available parsed sheet, its exact columns and row count."""
        return _json(session.manifest())

    @tool
    def inspect_table(
        table_name: str,
        start_row: int = 0,
        limit: int = 20,
        columns: list[str] | None = None,
    ) -> str:
        """Read actual parsed rows from one table. Use exact table and column names."""
        try:
            return _json(session.inspect_table(table_name, start_row, limit, columns))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def inspect_column(table_name: str, column: str, limit: int = 300) -> str:
        """Read a complete column with row positions, uniqueness and numeric profile."""
        try:
            return _json(session.inspect_column(table_name, column, limit))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def search_rows(
        table_name: str,
        query: str,
        columns: list[str] | None = None,
        limit: int = 30,
    ) -> str:
        """Find rows containing text in selected columns of a parsed table."""
        try:
            return _json(session.search_rows(table_name, query, columns, limit))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def inspect_raw_region(table_name: str, cell_range: str) -> str:
        """Read an exact Excel cell range when parsed headers or layout look damaged."""
        try:
            return _json(session.inspect_raw_region(table_name, cell_range))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def run_pandas_analysis(code: str) -> str:
        """Run read-only Pandas code over tables['table_0'], tables['table_1'], etc.

        pd, np, math, re, tables and df are preloaded. Imports and file/network I/O
        are forbidden. Assign the final scalar/list/DataFrame to `result`. Assign
        supporting unaggregated source rows to `evidence`. For aggregation,
        comparison and chart tasks this is mandatory. Preserve `_source_row` and
        `_source_table_id`; never assign the aggregated `result` to `evidence`.
        """
        return _json(session.run_pandas(code))

    @tool
    def derive_semantic_dimension(
        table_name: str,
        source_column: str,
        target_dimension: str,
    ) -> str:
        """Derive a missing semantic column with row-level provenance.

        Use for stable enrichment such as province from a city, district or
        landmark name. The enriched column is written back to the named sandbox
        table for later Pandas calls. Check coverage and unresolved_values.
        """
        return _json(
            session.derive_dimension(table_name, source_column, target_dimension)
        )

    @tool
    def analyze_relationships(
        table_name: str,
        columns: list[str],
        target_column: str | None = None,
        significance_level: float = 0.05,
    ) -> str:
        """Run type-aware statistical relationship analysis on exact columns.

        Numeric pairs use Pearson and Spearman correlation, categorical pairs use
        a chi-square test, and categorical/numeric pairs use a group comparison.
        Use target_column when several predictors should each be compared with one
        outcome column.
        """
        try:
            return _json(
                session.analyze_relationships(
                    table_name,
                    columns,
                    target_column,
                    significance_level,
                )
            )
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def summarize_table(table_name: str) -> str:
        """Profile an entire table for purpose, content, key values and quality issues."""
        try:
            return _json(session.summarize_table(table_name))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def generate_chart_from_latest_result(
        x_column: str,
        y_column: str,
        chart_type: str = "bar",
        title: str = "",
        x_axis_label: str = "",
        y_axis_label: str = "",
    ) -> str:
        """Create a chart artifact from the most recent Pandas result rows.

        Run run_pandas_analysis first. Choose exact result column names for x and y.
        Supported chart types: bar, line, scatter, radar, pie and doughnut.
        """
        return _json(
            session.generate_chart(
                x_column,
                y_column,
                chart_type,
                title,
                x_axis_label,
                y_axis_label,
            )
        )

    @tool
    def explore_spreadsheet_structure(
        table_indices: list[int] | None = None,
    ) -> str:
        """Call the bounded render/vision spreadsheet explorer for ambiguous layouts.

        Use only after ordinary parsed-row and raw-cell inspection cannot resolve a
        merged header, horizontal matrix or visually encoded structure.
        """
        return _json(session.explore_structure(table_indices))

    return [
        list_tables,
        inspect_table,
        inspect_column,
        search_rows,
        inspect_raw_region,
        derive_semantic_dimension,
        run_pandas_analysis,
        analyze_relationships,
        summarize_table,
        generate_chart_from_latest_result,
        explore_spreadsheet_structure,
    ]


def _build_model(
    config: MainAgentConfig,
    *,
    model_name: str | None = None,
) -> ChatOpenAI:
    _load_env_files()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")
    return ChatOpenAI(
        model=(
            model_name
            or os.environ.get("TABREC_PLANNER_MODEL", config.planner_model)
        ),
        api_key=api_key,
        base_url=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL),
        temperature=0,
        # One model object serves a whole inner ReAct loop, so this is the budget
        # as of loop construction rather than a live value. Callers that run many
        # loops per request (the Pro plan stages) rebuild the model each stage,
        # which is where the budget actually gets re-read.
        timeout=bounded_timeout(float(config.planner_timeout_seconds)),
        max_retries=config.planner_max_retries,
    )


def _clean_code(code: str) -> str:
    cleaned = str(code or "").strip()
    cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return "\n".join(
        line
        for line in cleaned.splitlines()
        if not re.match(
            r"^\s*(?:from\s+(?:pandas|numpy|math|re)\s+import|import\s+(?:pandas|numpy|math|re)\b)",
            line,
        )
    ).strip()


def _has_source_provenance(rows: list[dict[str, Any]]) -> bool:
    return bool(rows) and all(
        row.get("_source_row") is not None
        and bool(row.get("_source_table_id"))
        for row in rows
        if isinstance(row, dict)
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _final_ai_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if not isinstance(message, AIMessage) or getattr(message, "tool_calls", None):
            continue
        content = message.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "\n".join(part for part in parts if part).strip()
    return ""


def _route_history(messages: list[Any]) -> list[str]:
    history = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in getattr(message, "tool_calls", None) or []:
                history.append(f"tool:{call.get('name')}")
    history.append("final")
    return history


def serialize_tool_trace(messages: list[Any], content_limit: int = 4000) -> list[dict[str, Any]]:
    """Return a compact, JSON-safe trace for benchmark debugging."""

    trace: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in getattr(message, "tool_calls", None) or []:
                trace.append(
                    {
                        "kind": "tool_call",
                        "name": call.get("name"),
                        "args": call.get("args"),
                    }
                )
        elif isinstance(message, ToolMessage):
            content = str(message.content)
            trace.append(
                {
                    "kind": "tool_result",
                    "name": getattr(message, "name", None),
                    "content": content[:content_limit],
                    "truncated": len(content) > content_limit,
                }
            )
    return trace


def extract_tool_results(messages: list[Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        try:
            data = json.loads(str(message.content))
        except (TypeError, ValueError, json.JSONDecodeError):
            data = {"success": False, "raw": str(message.content)}
        results.append(
            {
                "tool_name": getattr(message, "name", None) or "tool",
                "data": data if isinstance(data, dict) else {"value": data},
            }
        )
    return results


def _performance(
    messages: list[Any],
    total_ms: int,
    retrieval_ms: int,
    agent_ms: int,
) -> dict[str, Any]:
    calls = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        usage = message.usage_metadata or {}
        calls.append(
            {
                "purpose": "langchain_create_agent",
                "provider": "dashscope",
                "model": str(message.response_metadata.get("model_name") or "qwen-plus"),
                "prompt_tokens": int(usage.get("input_tokens") or 0),
                "completion_tokens": int(usage.get("output_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                # DashScope's implicit context cache reports hits here. Within a
                # run the message list only grows, so the prefix stays stable and
                # the hit rate climbs with each step.
                "cached_tokens": int(
                    (usage.get("input_token_details") or {}).get("cache_read") or 0
                ),
                "success": True,
            }
        )
    return {
        "total_elapsed_ms": total_ms,
        "phase_elapsed_ms": {
            "retrieval": retrieval_ms,
            "planning": 0,
            "execution": agent_ms,
            "synthesis": 0,
        },
        "nodes": [],
        "llm": {
            "call_count": len(calls),
            "successful_calls": len(calls),
            "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
            "completion_tokens": sum(call["completion_tokens"] for call in calls),
            "total_tokens": sum(call["total_tokens"] for call in calls),
            "cached_tokens": sum(call["cached_tokens"] for call in calls),
            "calls": calls,
        },
        "token_scope": "DashScope calls made by LangChain create_agent only.",
    }
