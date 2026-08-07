from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.messages import AIMessage
from langchain.tools import tool
from langgraph.types import interrupt

from tabrec_agent.integrations.mimo_rag import _tokens
from tabrec_agent.langchain_baseline import _build_model
from tabrec_agent.metrics import record_llm_call
from tabrec_agent.schemas import (
    CandidateInspection,
    MainAgentConfig,
    SourceDecision,
    SourceRejection,
    TableIR,
    TableSelectionCandidate,
)
from tabrec_agent.state import AgentState


SOURCE_SELECTOR_PROMPT = """You are TabRec's read-only source selection agent.

The outer RAG system has returned several candidate Excel tables. They are
alternatives, not data partitions to union. Your only job is to inspect enough
real table evidence to choose exactly one source for the downstream analysis
agent. Do not answer the user's business question and do not calculate its final
result.

Rules:
1. Retrieval rank and score are clues, never proof. Prefer the table whose actual
   scope, fields, entities, time coverage and rows support the complete question.
   Semantic and temporal scope are hard constraints: a closed historical period
   does not satisfy a current, latest, all-existing or "up to now" question unless
   the user explicitly asks for that period.
2. All candidates already have deterministic shallow profiles. Use tools when a
   profile is insufficient; when it is sufficient, decide immediately without
   calling list_candidate_profiles again. For a close decision, make at most one
   targeted row or column inspection before deciding.
3. Identical fingerprints mean duplicate content. Choose one representative,
   normally the higher-ranked candidate, and explicitly reject the duplicate.
4. Select exactly one table. Never combine candidates and never return several
   selected IDs.
5. Do not prefer a candidate merely because it has more rows or a more convenient
   ready-made column. Row count is not completeness, and downstream code may
   derive fields from valid source values. Never change the user's scope just to
   make the calculation easier. When actual scope evidence is otherwise tied,
   prefer the higher retrieval rank.
6. Ask the user only when two genuinely different versions or scopes remain
   equally plausible after inspection. Explain the concrete ambiguity.
7. You have at most one tool call. After that observation, stop exploring.
8. Return only one JSON object with this exact shape:
   {"action":"select|ask_user","selected_table_id":"id or null",
    "reason":"...","supporting_evidence":["..."],
    "rejected_candidates":[{"table_id":"...","reason":"..."}],
    "candidate_table_ids":["..."],"question":"...",
    "selector":"langchain_react_bounded"}
"""


@dataclass
class SourceSelectorRun:
    decision: SourceDecision
    messages: list[Any]
    elapsed_ms: int


class SourceSelectorSession:
    def __init__(
        self,
        tables: list[TableIR],
        inspections: list[CandidateInspection],
    ) -> None:
        self.tables = {table.table_id: table for table in tables}
        self.inspections = {item.table_id: item for item in inspections}

    def list_profiles(self) -> list[dict[str, Any]]:
        return [item.model_dump() for item in self.inspections.values()]

    def inspect_candidate(
        self,
        table_id: str,
        start_row: int = 0,
        limit: int = 20,
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        table = self._table(table_id)
        selected = columns or table.columns
        unknown = [column for column in selected if column not in table.columns]
        if unknown:
            return {"success": False, "error": f"Unknown columns: {unknown}"}
        start = max(0, int(start_row))
        size = max(1, min(int(limit), 100))
        rows = [
            {"_source_row": index, **{column: row.get(column) for column in selected}}
            for index, row in enumerate(table.rows[start : start + size], start=start)
        ]
        return {
            "success": True,
            "table_id": table_id,
            "columns": selected,
            "start_row": start,
            "returned_rows": len(rows),
            "rows": rows,
        }

    def inspect_candidate_column(
        self,
        table_id: str,
        column: str,
        limit: int = 300,
    ) -> dict[str, Any]:
        table = self._table(table_id)
        if column not in table.columns:
            return {"success": False, "error": f"Unknown column: {column}"}
        values = [
            {"_source_row": index, "value": row.get(column)}
            for index, row in enumerate(table.rows[: max(1, min(int(limit), 1000))])
        ]
        return {
            "success": True,
            "table_id": table_id,
            "column": column,
            "row_count": len(table.rows),
            "unique_count": len({str(item["value"]) for item in values}),
            "values": values,
        }

    def search_candidate_rows(
        self,
        table_id: str,
        query: str,
        columns: list[str] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        table = self._table(table_id)
        selected = columns or table.columns
        unknown = [column for column in selected if column not in table.columns]
        if unknown:
            return {"success": False, "error": f"Unknown columns: {unknown}"}
        query_tokens = _tokens(query)
        matches: list[dict[str, Any]] = []
        for index, row in enumerate(table.rows):
            text = " ".join(str(row.get(column, "")) for column in selected)
            overlap = sorted(query_tokens & _tokens(text))
            if not overlap:
                continue
            matches.append(
                {
                    "_source_row": index,
                    "_matched_terms": overlap,
                    **{column: row.get(column) for column in selected},
                }
            )
            if len(matches) >= max(1, min(int(limit), 100)):
                break
        return {
            "success": True,
            "table_id": table_id,
            "query": query,
            "matches": matches,
        }

    def compare_candidate_fingerprints(self) -> dict[str, Any]:
        groups: dict[str, list[str]] = {}
        for item in self.inspections.values():
            groups.setdefault(item.content_fingerprint, []).append(item.table_id)
        return {
            "success": True,
            "duplicate_groups": [ids for ids in groups.values() if len(ids) > 1],
            "unique_fingerprint_count": len(groups),
        }

    def _table(self, table_id: str) -> TableIR:
        if table_id not in self.tables:
            raise ValueError(f"Unknown table_id: {table_id}")
        return self.tables[table_id]


def profile_source_candidates(state: AgentState) -> dict[str, Any]:
    """Build deterministic, shallow evidence for every normal RAG candidate."""

    payload = state["input"]
    if payload.oracle_workbook_paths:
        return {
            "candidate_inspections": [],
            "route_history": [*state.get("route_history", []), "source_selector_oracle_bypass"],
        }

    tables = (state.get("retrieved_tables") or [])[: payload.top_k]
    hits = {item.table_id: item for item in state.get("retrieval_hits") or []}
    cards = {item.table_id: item for item in state.get("retrieved_table_cards") or []}
    query_tokens = _tokens(payload.resolved_user_query or payload.user_query)
    inspections: list[CandidateInspection] = []

    for rank, table in enumerate(tables, start=1):
        card = cards.get(table.table_id)
        matched_rows = _matched_rows(table, query_tokens, limit=5)
        matched_terms = sorted(
            {
                term
                for row in matched_rows
                for term in row.get("_matched_terms", [])
            }
        )
        sample_rows = _sample_rows(table)
        inspections.append(
            CandidateInspection(
                table_id=table.table_id,
                workbook_id=table.workbook_id,
                sheet_name=table.sheet_name,
                title=table.title,
                retrieval_rank=rank,
                retrieval_score=float(getattr(hits.get(table.table_id), "score", 0.0)),
                row_count=len(table.rows),
                cell_range=table.cell_range,
                columns=list(table.columns),
                summary=(card.summary if card else ""),
                time_range=(card.time_range if card else None),
                unit_notes=(card.unit_notes if card else None),
                sample_rows=sample_rows,
                matched_rows=matched_rows,
                matched_terms=matched_terms,
                parser_issues=_parser_issues(table),
                content_fingerprint=_content_fingerprint(table),
            )
        )

    by_fingerprint: dict[str, list[str]] = {}
    for item in inspections:
        by_fingerprint.setdefault(item.content_fingerprint, []).append(item.table_id)
    inspections = [
        item.model_copy(
            update={
                "duplicate_candidate_ids": [
                    table_id
                    for table_id in by_fingerprint[item.content_fingerprint]
                    if table_id != item.table_id
                ]
            }
        )
        for item in inspections
    ]
    return {
        "candidate_inspections": inspections,
        "route_history": [
            *state.get("route_history", []),
            f"source_candidates_profiled:{len(inspections)}",
        ],
    }


def select_source_with_react(state: AgentState) -> dict[str, Any]:
    payload = state["input"]
    if payload.oracle_workbook_paths:
        return {
            "route_history": [*state.get("route_history", []), "source_selector_oracle_bypass"]
        }

    tables = state.get("retrieved_tables") or []
    inspections = state.get("candidate_inspections") or []
    candidate_ids = [item.table_id for item in inspections]
    if not tables or not candidate_ids:
        return {
            "source_decision": SourceDecision(
                action="ask_user",
                reason="没有可供验证的数据源候选。",
                question="请补充要查询的工作簿或数据范围。",
            )
        }
    if len(candidate_ids) == 1:
        decision = SourceDecision(
            action="select",
            selected_table_id=candidate_ids[0],
            reason="召回结果中只有一个经过实际解析的候选表。",
            supporting_evidence=["唯一候选，无需跨表消歧。"],
            candidate_table_ids=candidate_ids,
            selector="deterministic_single_candidate",
        )
        return _decision_update(state, decision)

    try:
        run = run_source_selector_agent(
            payload.contextual_query(),
            tables,
            inspections,
            state.get("config") or MainAgentConfig(),
        )
        _record_selector_usage(run.messages, run.elapsed_ms, state.get("config"))
        decision = _validate_decision(run.decision, candidate_ids)
    except Exception as error:  # noqa: BLE001
        decision = SourceDecision(
            action="ask_user",
            reason=f"自动选表未能形成可靠结论：{type(error).__name__}: {error}",
            candidate_table_ids=candidate_ids,
            question="这些候选表都与问题相关，请选择本次要使用的数据源。",
            selector="langchain_react_failed",
        )
    return _decision_update(state, decision)


def route_after_source_selection(state: AgentState) -> str:
    if state["input"].oracle_workbook_paths:
        return "selected"
    decision = state.get("source_decision")
    return "selected" if decision and decision.action == "select" else "ask_user"


def resolve_source_selection(state: AgentState) -> dict[str, Any]:
    decision = state.get("source_decision") or SourceDecision(
        action="ask_user",
        reason="候选数据源仍存在歧义。",
    )
    inspections = state.get("candidate_inspections") or []
    candidate_ids = {item.table_id for item in inspections}
    config = state.get("config") or MainAgentConfig()
    interventions = state.get("user_intervention_count", 0)

    if interventions >= config.max_user_interventions and inspections:
        fallback_id = inspections[0].table_id
        fallback = SourceDecision(
            action="select",
            selected_table_id=fallback_id,
            reason="已达到用户介入上限，回退到经过解析的最高排名候选。",
            supporting_evidence=[decision.reason],
            candidate_table_ids=list(candidate_ids),
            selector="rank_fallback_after_intervention_limit",
        )
        return _decision_update(state, fallback)

    selection = interrupt(
        {
            "kind": "table_selection",
            "decision_source": "source_selector",
            "question": decision.question or state["input"].user_query,
            "reason": decision.reason,
            "candidates": [_selection_candidate(item).model_dump() for item in inspections],
            "allow_agent_continue": False,
        }
    )
    selected_id = _selected_table_id(selection)
    if selected_id not in candidate_ids:
        selected_id = inspections[0].table_id
        reason = "收到无效候选编号，已回退到经过解析的最高排名候选。"
    else:
        reason = "用户根据候选表证据确认了本次数据源。"
    resolved = SourceDecision(
        action="select",
        selected_table_id=selected_id,
        reason=reason,
        supporting_evidence=[decision.reason],
        candidate_table_ids=[item.table_id for item in inspections],
        selector="user_selected",
    )
    update = _decision_update(state, resolved)
    update["user_intervention_count"] = interventions + 1
    return update


def run_source_selector_agent(
    question: str,
    tables: list[TableIR],
    inspections: list[CandidateInspection],
    config: MainAgentConfig,
) -> SourceSelectorRun:
    session = SourceSelectorSession(tables, inspections)

    @tool
    def inspect_candidate(
        table_id: str,
        start_row: int = 0,
        limit: int = 20,
        columns: list[str] | None = None,
    ) -> str:
        """Read actual parsed rows from exactly one candidate table."""
        try:
            return _json(session.inspect_candidate(table_id, start_row, limit, columns))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def inspect_candidate_column(
        table_id: str,
        column: str,
        limit: int = 300,
    ) -> str:
        """Read a complete candidate column with source row positions."""
        try:
            return _json(session.inspect_candidate_column(table_id, column, limit))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    @tool
    def search_candidate_rows(
        table_id: str,
        query: str,
        columns: list[str] | None = None,
        limit: int = 30,
    ) -> str:
        """Search one candidate's real rows for question entities or field values."""
        try:
            return _json(session.search_candidate_rows(table_id, query, columns, limit))
        except Exception as error:  # noqa: BLE001
            return _json({"success": False, "error": str(error)})

    agent = create_agent(
        model=_build_model(config, model_name=config.source_selector_model),
        tools=[
            inspect_candidate,
            inspect_candidate_column,
            search_candidate_rows,
        ],
        system_prompt=SOURCE_SELECTOR_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(run_limit=1, exit_behavior="continue"),
            ModelCallLimitMiddleware(run_limit=2, exit_behavior="end"),
        ],
    )
    prompt = (
        f"用户问题：\n{question}\n\n"
        "候选表浅层证据如下。必要时调用工具核实，然后只做选表决策：\n"
        + _json(session.list_profiles())
    )
    started = time.monotonic()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config={"recursion_limit": 10},
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    messages = list(result.get("messages") or [])
    decision = SourceDecision.model_validate(_decision_payload(messages))
    return SourceSelectorRun(
        decision=decision,
        messages=messages,
        elapsed_ms=elapsed_ms,
    )


def selected_source_tables(state: AgentState) -> list[TableIR]:
    """Return the tables physically visible to the downstream analysis agent."""

    tables = state.get("retrieved_tables") or []
    if state["input"].oracle_workbook_paths:
        return tables
    decision = state.get("source_decision")
    selected_id = decision.selected_table_id if decision else None
    if not selected_id:
        return []
    return [table for table in tables if table.table_id == selected_id][:1]


def selected_source_context(state: AgentState, table: TableIR) -> str:
    inspection = next(
        (
            item
            for item in state.get("candidate_inspections") or []
            if item.table_id == table.table_id
        ),
        None,
    )
    decision = state.get("source_decision")
    payload = {
        "selection": decision.model_dump() if decision else None,
        "selected_profile": inspection.model_dump() if inspection else None,
    }
    return "外层 Source Selector 已锁定唯一数据源：\n" + _json(payload)


def _decision_update(state: AgentState, decision: SourceDecision) -> dict[str, Any]:
    suffix = decision.selected_table_id or "ask_user"
    return {
        "source_decision": decision,
        "route_history": [
            *state.get("route_history", []),
            f"source_selector_{decision.action}:{suffix}",
        ],
    }


def _validate_decision(
    decision: SourceDecision,
    candidate_ids: list[str],
) -> SourceDecision:
    if decision.action == "select" and decision.selected_table_id in candidate_ids:
        return decision.model_copy(update={"candidate_table_ids": candidate_ids})
    if decision.action == "ask_user":
        return decision.model_copy(
            update={
                "selected_table_id": None,
                "candidate_table_ids": candidate_ids,
                "question": decision.question or "请选择本次要使用的数据源。",
            }
        )
    return SourceDecision(
        action="ask_user",
        reason="自动选表返回了不在当前 Top K 中的数据源。",
        candidate_table_ids=candidate_ids,
        question="请选择本次要使用的数据源。",
        selector="invalid_structured_decision",
    )


def _matched_rows(
    table: TableIR,
    query_tokens: set[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    ranked: list[tuple[int, int, dict[str, Any], list[str]]] = []
    for index, row in enumerate(table.rows):
        overlap = sorted(query_tokens & _tokens(" ".join(str(value) for value in row.values())))
        if overlap:
            ranked.append((len(overlap), index, row, overlap))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [
        {"_source_row": index, "_matched_terms": overlap, **row}
        for _, index, row, overlap in ranked[:limit]
    ]


def _sample_rows(table: TableIR) -> list[dict[str, Any]]:
    if len(table.rows) <= 5:
        return [{"_source_row": index, **row} for index, row in enumerate(table.rows)]
    indices = [0, 1, 2, len(table.rows) - 2, len(table.rows) - 1]
    return [{"_source_row": index, **table.rows[index]} for index in indices]


def _parser_issues(table: TableIR) -> list[str]:
    issues: list[str] = []
    generic = [
        column
        for column in table.columns
        if str(column).lower().startswith(("column_", "unnamed:"))
    ]
    if generic:
        issues.append(f"存在 {len(generic)} 个通用占位列名，表头可能未完全解析。")
    if len(set(table.columns)) != len(table.columns):
        issues.append("解析后的列名存在重复。")
    if not table.rows:
        issues.append("表格没有解析出数据行。")
    return issues


def _content_fingerprint(table: TableIR) -> str:
    payload = {
        "columns": [str(column).strip() for column in table.columns],
        "rows": [
            {str(key).strip(): _normalize_value(value) for key, value in row.items()}
            for row in table.rows
        ],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        return round(value, 10)
    return str(value).strip()


def _selection_candidate(item: CandidateInspection) -> TableSelectionCandidate:
    return TableSelectionCandidate(
        table_id=item.table_id,
        workbook_id=item.workbook_id,
        sheet_name=item.sheet_name,
        title=item.title,
        score=item.retrieval_score,
        summary=item.summary,
        columns=item.columns,
    )


def _selected_table_id(selection: object) -> str:
    if isinstance(selection, str):
        return selection
    if isinstance(selection, dict):
        return str(selection.get("selected_table_id") or "")
    return ""


def _record_selector_usage(
    messages: list[Any],
    elapsed_ms: int,
    config: MainAgentConfig | None,
) -> None:
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    for index, message in enumerate(ai_messages):
        usage = message.usage_metadata or {}
        record_llm_call(
            purpose="source_selector",
            provider="dashscope",
            model=str(
                message.response_metadata.get("model_name")
                or getattr(config, "source_selector_model", "qwen-plus")
            ),
            elapsed_ms=elapsed_ms if index == len(ai_messages) - 1 else 0,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            success=True,
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _decision_payload(messages: list[Any]) -> dict[str, Any]:
    text = ""
    for message in reversed(messages):
        if not isinstance(message, AIMessage) or getattr(message, "tool_calls", None):
            continue
        content = message.content
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            text = "\n".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ).strip()
        if text:
            break
    if not text:
        raise ValueError("Source Selector reached its model-call limit without a decision")
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Source Selector did not return a JSON object")
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Source Selector decision must be a JSON object")
    return payload
