"""An outer review failure must repair the previous run, not restart it."""

import pytest
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tabrec_agent import langchain_baseline
from tabrec_agent.langchain_baseline import (
    ExcelToolSession,
    _continuable_history,
    _tool_rounds,
    _trim_history,
    run_langchain_agent_on_tables,
)
from tabrec_agent.nodes.langchain_react import prepare_langchain_retry
from tabrec_agent.schemas import MainAgentConfig, TableIR


def _table(table_id: str = "wb::sheet::A1:B3") -> TableIR:
    return TableIR(
        table_id=table_id,
        workbook_id="/tmp/wb.xlsx",
        sheet_id="wb::sheet",
        sheet_name="sheet",
        cell_range="A1:B3",
        columns=["城市", "投资"],
        rows=[
            {"城市": "上海", "投资": 120},
            {"城市": "北京", "投资": 90},
        ],
        metadata={"data_start_row": 2},
    )


class _FakeAgent:
    """Records what the harness replays and emits one tool round per invoke."""

    def __init__(self) -> None:
        self.inputs: list[list] = []
        self.round = 0

    def invoke(self, payload, config=None):
        messages = list(payload["messages"])
        self.inputs.append(messages)
        self.round += 1
        call_id = f"call_{self.round}"
        return {
            "messages": [
                *messages,
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_pandas_analysis",
                            "args": {"code": "result = 1"},
                            "id": call_id,
                        }
                    ],
                ),
                ToolMessage(
                    content='{"success": true, "result_rows": [{"投资": 120}]}',
                    tool_call_id=call_id,
                    name="run_pandas_analysis",
                ),
                AIMessage(content=f"答案第 {self.round} 版"),
            ]
        }


@pytest.fixture
def fake_agent(monkeypatch):
    agent = _FakeAgent()
    monkeypatch.setattr(langchain_baseline, "create_agent", lambda **_: agent)
    monkeypatch.setattr(langchain_baseline, "_build_model", lambda *_, **__: object())
    return agent


def test_retry_replays_prior_conversation_instead_of_restarting(fake_agent):
    first = run_langchain_agent_on_tables("哪个城市投资最高？", [_table()])

    assert first.continued is False
    assert len(fake_agent.inputs[0]) == 1

    second = run_langchain_agent_on_tables(
        "哪个城市投资最高？",
        [_table()],
        repair_feedback="答案缺少单位。",
        prior_messages=first.messages,
        session_snapshot=first.session_snapshot,
    )

    assert second.continued is True
    replayed = fake_agent.inputs[1]
    # The whole first round is replayed, with only the review feedback appended.
    assert len(replayed) == len(first.messages) + 1
    assert replayed[: len(first.messages)] == first.messages
    assert isinstance(replayed[-1], HumanMessage)
    assert "答案缺少单位。" in replayed[-1].content
    assert "不要重跑已经成功的探索步骤" in replayed[-1].content


def test_continued_run_reports_only_the_new_round(fake_agent):
    first = run_langchain_agent_on_tables("哪个城市投资最高？", [_table()])
    second = run_langchain_agent_on_tables(
        "哪个城市投资最高？",
        [_table()],
        repair_feedback="答案缺少单位。",
        prior_messages=first.messages,
        session_snapshot=first.session_snapshot,
    )

    # Observations, tokens and route history must not double-count round one.
    assert len(second.tool_results) == 1
    assert second.route_history == ["tool:run_pandas_analysis", "final"]
    assert second.performance["llm"]["call_count"] == 2
    assert second.answer == "答案第 2 版"
    # The full transcript still grows, so round three can continue from it.
    assert len(second.messages) == len(first.messages) + 4


def test_continued_run_never_resurfaces_the_rejected_answer(monkeypatch):
    """A round that ends without a fresh answer must fail, not reuse the old one."""

    first_messages = [
        HumanMessage(content="task"),
        AIMessage(content="被审查驳回的答案"),
    ]

    class _SilentAgent:
        def invoke(self, payload, config=None):
            # The round hits its step limit mid-tool and never writes an answer.
            return {
                "messages": [
                    *payload["messages"],
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "t", "args": {}, "id": "c9"}],
                    ),
                ]
            }

    monkeypatch.setattr(langchain_baseline, "create_agent", lambda **_: _SilentAgent())
    monkeypatch.setattr(langchain_baseline, "_build_model", lambda *_, **__: object())

    run = run_langchain_agent_on_tables(
        "哪个城市投资最高？",
        [_table()],
        repair_feedback="答案缺少单位。",
        prior_messages=first_messages,
    )

    assert run.answer == ""


def test_disabled_history_falls_back_to_a_cold_restart(fake_agent):
    config = MainAgentConfig(react_keep_history_on_retry=False)
    first = run_langchain_agent_on_tables("哪个城市投资最高？", [_table()], config=config)
    run_langchain_agent_on_tables(
        "哪个城市投资最高？",
        [_table()],
        config=config,
        repair_feedback="答案缺少单位。",
        prior_messages=first.messages,
        session_snapshot=first.session_snapshot,
    )

    assert len(fake_agent.inputs[1]) == 1
    assert "上一轮输出审查反馈" in fake_agent.inputs[1][0].content


def test_session_snapshot_restores_derived_columns():
    session = ExcelToolSession([_table()], question="q")
    session.table_records["table_0"] = [
        {**row, "省份": "直辖市"} for row in session.table_records["table_0"]
    ]
    session.derived_tables.add("table_0")
    session.latest_result_rows = [{"投资": 120}]

    restored = ExcelToolSession([_table()], question="q")
    assert "省份" not in restored.table_records["table_0"][0]

    restored.restore(session.snapshot())

    assert restored.table_records["table_0"][0]["省份"] == "直辖市"
    assert restored.latest_result_rows == [{"投资": 120}]
    # Untouched tables are rebuilt from TableIR, so they stay out of the snapshot.
    assert list(session.snapshot()["derived_table_records"]) == ["table_0"]


def test_prepare_retry_keeps_the_transcript_and_session():
    state = {
        "artifact_review": None,
        "verification": None,
        "react_messages": [HumanMessage(content="q")],
        "react_session_snapshot": {"latest_result_rows": [{"a": 1}]},
        "route_history": [],
    }

    updates = prepare_langchain_retry(state)

    assert "react_messages" not in updates
    assert "react_session_snapshot" not in updates
    assert updates["compute_result"] is None
    assert updates["route_history"] == ["langchain_react_continue"]


def test_history_trimming_never_splits_a_tool_call_from_its_result():
    messages = [HumanMessage(content="task")]
    for index in range(4):
        call_id = f"call_{index}"
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "t", "args": {}, "id": call_id}],
                ),
                ToolMessage(content="x" * 100, tool_call_id=call_id, name="t"),
            ]
        )

    trimmed = _trim_history(messages, max_chars=250)

    assert trimmed[0] is messages[0]
    for block in _tool_rounds(trimmed[1:]):
        call_ids = {
            call["id"]
            for message in block
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        }
        result_ids = {
            message.tool_call_id
            for message in block
            if isinstance(message, ToolMessage)
        }
        assert call_ids == result_ids
    assert len(trimmed) < len(messages)


def test_continuable_history_drops_system_prompt_and_truncates_tool_output():
    config = MainAgentConfig(react_history_tool_content_limit=500)
    messages = [
        SystemMessage(content="system prompt"),
        HumanMessage(content="task"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
        ToolMessage(content="y" * 5000, tool_call_id="c1", name="t"),
    ]

    history = _continuable_history(messages, config)

    assert not any(isinstance(message, SystemMessage) for message in history)
    tool_message = history[-1]
    assert len(tool_message.content) < 600
    assert tool_message.content.endswith("…[truncated]")
