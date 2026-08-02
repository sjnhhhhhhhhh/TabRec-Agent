import importlib
import json

from backend import _conversation_contexts
from tabrec_agent.integrations import qwen_planner
from tabrec_agent.nodes.resolve_follow_up import resolve_follow_up
from tabrec_agent.nodes.retrieve_tables import retrieve_tables
from tabrec_agent.schemas import (
    ConversationMessage,
    ConversationTurnContext,
    FollowUpDecision,
    InputPayload,
    MainAgentConfig,
    RetrievalHit,
    TableCard,
    TableIR,
)


def _context() -> ConversationTurnContext:
    return ConversationTurnContext(
        question="今年田径运动会各班积分最高的是谁？",
        answer_summary="x年级x班1排名第一。",
        workbook_path="/tmp/田径运动会积分表1.xlsx",
        sheet_name="Sheet1",
        table_id="sports-table",
        operation="calculate",
        query_spec={
            "operation": "calculate",
            "x_column": "班级名称",
            "value_column": "总积分",
            "sort_order": "desc",
            "limit": 1,
        },
    )


def test_follow_up_router_rewrites_and_reuses_previous_source(monkeypatch):
    monkeypatch.setattr(qwen_planner, "planner_available", lambda config: True)
    monkeypatch.setattr(
        qwen_planner,
        "chat_with_qwen",
        lambda *args, **kwargs: json.dumps(
            {
                "mode": "continue_source",
                "rewritten_query": (
                    "在田径运动会积分表中按总积分降序排列，"
                    "排名第三的班级及其班主任是谁？"
                ),
                "confidence": 0.96,
                "reason": "省略主语的连续排名追问。",
                "source_context_index": 0,
            },
            ensure_ascii=False,
        ),
    )
    state = {
        "input": InputPayload(
            user_query="那排名第三的呢？",
            conversation_contexts=[_context()],
        ),
        "config": MainAgentConfig(),
        "route_history": [],
        "errors": [],
    }

    update = resolve_follow_up(state)

    assert update["follow_up_decision"].mode == "continue_source"
    assert "排名第三" in update["input"].resolved_user_query
    assert update["route_history"] == ["follow_up:continue_source"]


def test_text_only_history_uses_small_model_and_rewrites_follow_up(monkeypatch):
    captured = {}
    monkeypatch.setattr(qwen_planner, "planner_available", lambda config: True)

    def fake_chat(*args, **kwargs):
        captured["messages"] = args[0]
        captured["model"] = kwargs.get("model")
        return json.dumps(
            {
                "mode": "continue_source",
                "rewritten_query": (
                    "在今年田径运动会各班总积分中，"
                    "罗瑞所带班级的总积分是否最低？"
                ),
                "confidence": 0.98,
                "reason": "延续上一轮班级积分比较任务。",
                "source_context_index": None,
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(qwen_planner, "chat_with_qwen", fake_chat)
    state = {
        "input": InputPayload(
            user_query="罗瑞班是最低的吗？",
            conversation_history=[
                ConversationMessage(
                    role="user",
                    content="今年运动会唐娜班比罗瑞班高多少分？",
                ),
                ConversationMessage(
                    role="assistant",
                    content="唐娜班比罗瑞班高13分。",
                ),
            ],
        ),
        "config": MainAgentConfig(),
        "route_history": [],
        "errors": [],
    }

    update = resolve_follow_up(state)

    assert captured["model"] == "qwen-turbo"
    assert "唐娜班比罗瑞班高多少分" in captured["messages"][1]["content"]
    assert update["follow_up_decision"].mode == "extend_source"
    assert "上一轮任务：今年运动会唐娜班比罗瑞班高多少分" in (
        update["input"].resolved_user_query
    )
    assert "总积分是否最低" in update["input"].resolved_user_query
    assert update["route_history"] == ["follow_up:extend_source"]


def test_first_turn_without_history_does_not_call_router(monkeypatch):
    monkeypatch.setattr(
        qwen_planner,
        "chat_with_qwen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected call")),
    )
    state = {
        "input": InputPayload(user_query="查询本年度销售额"),
        "config": MainAgentConfig(),
        "route_history": [],
        "errors": [],
    }

    update = resolve_follow_up(state)

    assert update["follow_up_decision"].mode == "new_task"
    assert update["route_history"] == ["follow_up:new_task"]


def test_continue_source_skips_global_rag(monkeypatch):
    table = TableIR(
        table_id="sports-table",
        workbook_id="/tmp/田径运动会积分表1.xlsx",
        sheet_id="Sheet1",
        sheet_name="Sheet1",
        cell_range="A1:C3",
        columns=["班级名称", "班主任", "总积分"],
        rows=[{"班级名称": "1班", "班主任": "唐娜", "总积分": 30}],
    )
    reused = {
        "retrieval_hits": [RetrievalHit(table_id=table.table_id, score=1.0)],
        "retrieved_table_cards": [
            TableCard(
                table_id=table.table_id,
                workbook_id=table.workbook_id,
                sheet_name=table.sheet_name,
                columns=table.columns,
                summary="田径运动会班级积分与班主任。",
                embedding_text="班级名称 班主任 总积分",
            )
        ],
        "retrieved_tables": [table],
    }
    retrieve_module = importlib.import_module("tabrec_agent.nodes.retrieve_tables")
    monkeypatch.setattr(
        retrieve_module,
        "_load_conversation_source",
        lambda *args, **kwargs: reused,
    )
    state = {
        "input": InputPayload(
            user_query="那排名第三的呢？",
            conversation_contexts=[_context()],
            resolved_user_query="在原表中查询总积分排名第三的班级。",
        ),
        "follow_up_decision": FollowUpDecision(
            mode="continue_source",
            rewritten_query="在原表中查询总积分排名第三的班级。",
            confidence=0.96,
            source_context_index=0,
        ),
    }

    result = retrieve_tables(state)

    assert result["retrieved_tables"][0].table_id == "sports-table"
    assert result["retrieval_hits"][0].score == 1.0


def test_backend_accepts_only_valid_recent_turn_contexts():
    contexts = _conversation_contexts(
        [
            {"not": "valid"},
            _context().model_dump(),
        ]
    )

    assert len(contexts) == 1
    assert contexts[0].sheet_name == "Sheet1"
