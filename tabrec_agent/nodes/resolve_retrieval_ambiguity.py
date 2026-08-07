from __future__ import annotations

import re
from pathlib import PurePath, PureWindowsPath

from langgraph.types import interrupt

from tabrec_agent.schemas import (
    MainAgentConfig,
    RetrievalDisambiguation,
    RetrievalHit,
    TableCard,
    TableIR,
    TableSelectionCandidate,
)
from tabrec_agent.state import AgentState


AGENT_CONTINUE = "__agent_continue__"


def resolve_retrieval_ambiguity(state: AgentState) -> dict:
    existing = state.get("retrieval_disambiguation")
    if existing and existing.selected_table_id:
        return _selection_update(state, existing.selected_table_id)

    assessment = assess_retrieval_ambiguity(state)
    if not assessment.required:
        return {"retrieval_disambiguation": assessment}

    selection = interrupt(
        {
            "kind": "table_selection",
            "question": state["input"].user_query,
            "reason": assessment.reason,
            "score_ratio": assessment.score_ratio,
            "candidates": [candidate.model_dump() for candidate in assessment.candidates],
            "allow_agent_continue": True,
        }
    )
    selected_table_id = _selected_table_id(selection)
    if selected_table_id == AGENT_CONTINUE:
        return {
            "retrieval_disambiguation": assessment.model_copy(
                update={
                    "resolution": "agent_continue",
                    "required": False,
                }
            ),
            "route_history": [
                *state.get("route_history", []),
                "retrieval_disambiguation_agent_continue",
            ],
        }

    candidate_ids = {candidate.table_id for candidate in assessment.candidates}
    if selected_table_id not in candidate_ids:
        selected_table_id = AGENT_CONTINUE
        return {
            "retrieval_disambiguation": assessment.model_copy(
                update={
                    "resolution": "agent_continue",
                    "required": False,
                    "reason": "收到无效候选编号，已让 Agent 继续自动判断。",
                }
            ),
            "route_history": [
                *state.get("route_history", []),
                "retrieval_disambiguation_invalid_selection",
            ],
        }
    return _selection_update(state, selected_table_id, assessment)


def assess_retrieval_ambiguity(state: AgentState) -> RetrievalDisambiguation:
    config = state.get("config") or MainAgentConfig()
    payload = state["input"]
    if not config.enable_retrieval_disambiguation or payload.oracle_workbook_paths:
        return RetrievalDisambiguation(reason="交互式消歧未启用或已由 Benchmark 指定工作簿。")

    candidates = build_table_selection_candidates(
        state.get("retrieval_hits") or [],
        state.get("retrieved_table_cards") or [],
        state.get("retrieved_tables") or [],
        limit=config.retrieval_disambiguation_max_candidates,
    )
    if len(candidates) < 2:
        return RetrievalDisambiguation(reason="有效候选不足两个，无需用户选择。")

    if _query_names_candidate(payload.user_query, candidates):
        return RetrievalDisambiguation(
            reason="用户问题已明确点名候选工作簿、Sheet 或表标题。",
            candidates=candidates,
        )

    top_score = abs(candidates[0].score)
    second_score = abs(candidates[1].score)
    denominator = max(top_score, 1e-9)
    score_ratio = min(second_score / denominator, 1.0)
    if score_ratio < config.retrieval_disambiguation_score_ratio:
        return RetrievalDisambiguation(
            reason="Top1 与 Top2 的相关性差距足够明确。",
            score_ratio=round(score_ratio, 4),
            candidates=candidates,
        )

    return RetrievalDisambiguation(
        required=True,
        reason=(
            "多个候选表格的相关性非常接近。请确认数据来源，"
            "可避免 Agent 继续逐表探索。"
        ),
        score_ratio=round(score_ratio, 4),
        candidates=candidates,
    )


def build_table_selection_candidates(
    hits: list[RetrievalHit],
    cards: list[TableCard],
    tables: list[TableIR],
    limit: int,
) -> list[TableSelectionCandidate]:
    hit_by_id = {hit.table_id: hit for hit in hits}
    card_by_id = {card.table_id: card for card in cards}
    table_by_id = {table.table_id: table for table in tables}
    ordered_ids = sorted(
        set(hit_by_id) & (set(card_by_id) | set(table_by_id)),
        key=lambda table_id: hit_by_id[table_id].score,
        reverse=True,
    )

    candidates: list[TableSelectionCandidate] = []
    seen_sources: set[tuple[str, str]] = set()
    for table_id in ordered_ids:
        card = card_by_id.get(table_id)
        table = table_by_id.get(table_id)
        workbook_id = card.workbook_id if card else table.workbook_id
        sheet_name = card.sheet_name if card else table.sheet_name
        source_key = (workbook_id, sheet_name)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        candidates.append(
            TableSelectionCandidate(
                table_id=table_id,
                workbook_id=workbook_id,
                sheet_name=sheet_name,
                title=(card.title if card else table.title),
                score=float(hit_by_id[table_id].score),
                summary=(card.summary if card else ""),
                columns=list(card.columns if card else table.columns),
            )
        )
        if len(candidates) >= limit:
            break
    return candidates


def _query_names_candidate(
    query: str,
    candidates: list[TableSelectionCandidate],
) -> bool:
    normalized_query = _normalize_name(query)
    for candidate in candidates:
        workbook_name = _basename(candidate.workbook_id)
        source_names = {
            workbook_name,
            re.sub(r"\.(xlsx?|csv)$", "", workbook_name, flags=re.IGNORECASE),
            candidate.title or "",
        }
        for name in source_names:
            normalized_name = _normalize_name(name)
            # Short generic stems such as "建筑容量" often occur inside a broader
            # query without identifying a workbook. Only substantial source names
            # count as an explicit choice; otherwise close scores should ask.
            if len(normalized_name) >= 5 and normalized_name in normalized_query:
                return True

        normalized_sheet = _normalize_name(candidate.sheet_name)
        if len(normalized_sheet) >= 4 and normalized_sheet in normalized_query:
            return True
    return False


def _selection_update(
    state: AgentState,
    selected_table_id: str,
    assessment: RetrievalDisambiguation | None = None,
) -> dict:
    hits = [
        hit for hit in state.get("retrieval_hits") or [] if hit.table_id == selected_table_id
    ]
    cards = [
        card
        for card in state.get("retrieved_table_cards") or []
        if card.table_id == selected_table_id
    ]
    tables = [
        table
        for table in state.get("retrieved_tables") or []
        if table.table_id == selected_table_id
    ]
    if not hits or not tables:
        return {
            "retrieval_disambiguation": RetrievalDisambiguation(
                reason="先前选择的表格已不在当前召回结果中，Agent 将继续自动判断。",
                resolution="agent_continue",
            )
        }

    current = assessment or state.get("retrieval_disambiguation") or RetrievalDisambiguation()
    return {
        "retrieval_hits": hits,
        "retrieved_table_cards": cards,
        "retrieved_tables": tables,
        "retrieval_disambiguation": current.model_copy(
            update={
                "required": False,
                "selected_table_id": selected_table_id,
                "resolution": "user_selected",
            }
        ),
        "route_history": [
            *state.get("route_history", []),
            f"retrieval_disambiguation_selected:{selected_table_id}",
        ],
    }


def _selected_table_id(selection: object) -> str:
    if isinstance(selection, str):
        return selection
    if isinstance(selection, dict):
        value = selection.get("selected_table_id")
        return str(value or AGENT_CONTINUE)
    return AGENT_CONTINUE


def _normalize_name(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).lower())


def _basename(value: str) -> str:
    if "\\" in value:
        return PureWindowsPath(value).name
    return PurePath(value).name
