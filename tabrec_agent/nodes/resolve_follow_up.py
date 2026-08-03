from __future__ import annotations

import json
import os
from typing import Any

from tabrec_agent.schemas import AgentError, FollowUpDecision
from tabrec_agent.state import AgentState


def resolve_follow_up(state: AgentState) -> dict:
    """Decide whether a new turn should inherit the previous spreadsheet source."""

    payload = state["input"]
    contexts = [
        item for item in payload.conversation_contexts[-3:] if item.workbook_path
    ]
    history = payload.conversation_history[-6:]
    if not contexts and not history:
        decision = FollowUpDecision(
            mode="new_task",
            rewritten_query=payload.user_query,
            confidence=1.0,
            reason="No previous conversation is available.",
        )
        return _decision_update(state, decision)

    config = state.get("config")
    try:
        from tabrec_agent.integrations.qwen_planner import (
            _extract_json,
            chat_with_qwen,
            planner_available,
        )

        if not config or not planner_available(config):
            raise RuntimeError("Follow-up router model is unavailable")
        raw = _extract_json(
            chat_with_qwen(
                [
                    {
                        "role": "system",
                        "content": (
                            "Classify spreadsheet follow-up turns and rewrite them "
                            "as self-contained questions. Return strict JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": _follow_up_prompt(
                            payload.user_query,
                            contexts,
                            history,
                        ),
                    },
                ],
                config,
                model=os.environ.get(
                    "TABREC_FOLLOW_UP_MODEL",
                    config.follow_up_router_model,
                ),
                purpose="follow_up_router",
            )
        )
        decision = FollowUpDecision.model_validate(raw)
        if not contexts and decision.mode == "continue_source":
            decision = decision.model_copy(
                update={
                    "mode": "extend_source",
                    "source_context_index": None,
                    "reason": (
                        decision.reason
                        or "Text history indicates a follow-up, but no reusable source pointer exists."
                    ),
                }
            )
        if (
            contexts
            and decision.mode != "new_task"
            and decision.source_context_index is None
        ):
            decision = decision.model_copy(
                update={"source_context_index": len(contexts) - 1}
            )
        if not decision.rewritten_query.strip():
            decision = decision.model_copy(
                update={"rewritten_query": payload.user_query}
            )
        if not contexts and decision.mode == "extend_source":
            decision = decision.model_copy(
                update={
                    "rewritten_query": _text_only_follow_up_query(
                        payload.user_query,
                        decision.rewritten_query,
                        history,
                    )
                }
            )
        if (
            contexts
            and decision.source_context_index is not None
            and not 0 <= decision.source_context_index < len(contexts)
        ):
            decision = FollowUpDecision(
                mode="new_task",
                rewritten_query=payload.user_query,
                confidence=0.0,
                reason="Router returned an invalid source context index.",
            )
        return _decision_update(state, decision)
    except Exception as error:  # noqa: BLE001
        decision = FollowUpDecision(
            mode="new_task",
            rewritten_query=payload.user_query,
            confidence=0.0,
            reason="Follow-up routing failed safely; use normal retrieval.",
        )
        return {
            **_decision_update(state, decision),
            "errors": [
                *state.get("errors", []),
                AgentError(
                    node="follow_up_router",
                    message=str(error),
                    detail={"fallback": "new_task"},
                ),
            ],
        }


def selected_conversation_context(state: AgentState) -> Any | None:
    decision = state.get("follow_up_decision")
    if not decision or decision.mode == "new_task":
        return None
    contexts = [
        item
        for item in state["input"].conversation_contexts[-3:]
        if item.workbook_path
    ]
    index = decision.source_context_index
    if index is None or not 0 <= index < len(contexts):
        return None
    return contexts[index]


def _decision_update(state: AgentState, decision: FollowUpDecision) -> dict:
    payload = state["input"]
    resolved_query = (
        decision.rewritten_query
        if decision.mode in {"continue_source", "extend_source"}
        else None
    )
    return {
        "follow_up_decision": decision,
        "input": payload.model_copy(update={"resolved_user_query": resolved_query}),
        "route_history": [
            *state.get("route_history", []),
            f"follow_up:{decision.mode}",
        ],
    }


def _follow_up_prompt(
    question: str,
    contexts: list[Any],
    history: list[Any],
) -> str:
    compact_contexts = []
    for index, item in enumerate(contexts):
        spec = item.query_spec or {}
        compact_contexts.append(
            {
                "context_index": index,
                "question": item.question,
                "answer_summary": item.answer_summary[:600],
                "workbook": item.workbook_path,
                "sheet": item.sheet_name,
                "operation": item.operation,
                "task_semantics": {
                    key: spec.get(key)
                    for key in (
                        "operation",
                        "x_column",
                        "y_column",
                        "value_column",
                        "answer_columns",
                        "analysis_columns",
                        "filter_conditions",
                        "sort_by",
                        "sort_order",
                        "limit",
                    )
                    if spec.get(key) not in (None, "", [], {})
                },
            }
        )
    schema = {
        "mode": "continue_source | extend_source | new_task",
        "rewritten_query": "self-contained Chinese question",
        "confidence": 0.0,
        "reason": "short reason",
        "source_context_index": None,
    }
    compact_history = [
        {"role": item.role, "content": item.content[:800]}
        for item in history
    ]
    return f"""
Decide how the current question relates to recent spreadsheet tasks.

Modes:
- continue_source: the question is a follow-up, correction, alternate ranking,
  alternate visualization, or omitted-subject continuation that can be answered
  from one previous workbook. Reuse that workbook and skip global retrieval.
- extend_source: the question continues a previous task but explicitly needs
  additional workbooks or periods. Also use this for an obvious textual
  follow-up when structured source metadata is unavailable: rewrite the question
  completely, then retrieve again.
- new_task: the subject or requested dataset changed, or continuity is uncertain.

Rewrite follow-ups into a self-contained question that preserves the previous
entity, metric, filters and source semantics. Do not copy a previous final answer
as fact. Pronouns, omitted metrics, comparative references, ranking continuations,
and yes/no checks about an entity from the previous turn are strong follow-up
signals. For example, after comparing class scores, "罗瑞班是最低的吗？" continues
the same class-score task. When uncertain, choose new_task. Return JSON only.

Current question:
{question}

Recent structured task contexts:
{json.dumps(compact_contexts, ensure_ascii=False, default=str, indent=2)}

Recent conversation text:
{json.dumps(compact_history, ensure_ascii=False, default=str, indent=2)}

Output schema:
{json.dumps(schema, ensure_ascii=False, indent=2)}
""".strip()


def _text_only_follow_up_query(
    question: str,
    rewritten_query: str,
    history: list[Any],
) -> str:
    previous_question = next(
        (
            item.content.strip()
            for item in reversed(history)
            if item.role == "user" and item.content.strip()
        ),
        "",
    )
    if not previous_question:
        return rewritten_query or question
    return (
        f"上一轮任务：{previous_question[:600]}\n"
        f"当前连续追问（已改写）：{(rewritten_query or question)[:600]}"
    )
