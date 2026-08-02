from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from tabrec_agent.nodes.resolve_retrieval_ambiguity import (
    assess_retrieval_ambiguity,
    resolve_retrieval_ambiguity,
)
from tabrec_agent.nodes.react_loop import execute_react_action, plan_react_action
from tabrec_agent.schemas import (
    InputPayload,
    MainAgentConfig,
    QuerySpec,
    ReActAction,
    RetrievalHit,
    TableCard,
    TableIR,
    ToolObservation,
)
from tabrec_agent.state import AgentState


def _state(query: str = "哪个项目的收入最高") -> AgentState:
    tables = [
        TableIR(
            table_id="sales_a",
            workbook_id="项目经营分析A.xlsx",
            sheet_id="收入",
            sheet_name="收入",
            cell_range="A1:C5",
            title="项目收入",
            columns=["项目", "收入", "年度"],
            rows=[{"项目": "A", "收入": 100, "年度": 2024}],
        ),
        TableIR(
            table_id="sales_b",
            workbook_id="项目经营分析B.xlsx",
            sheet_id="收入",
            sheet_name="收入",
            cell_range="A1:C5",
            title="项目收入",
            columns=["项目", "收入", "年度"],
            rows=[{"项目": "B", "收入": 98, "年度": 2024}],
        ),
    ]
    cards = [
        TableCard(
            table_id=table.table_id,
            workbook_id=table.workbook_id,
            sheet_name=table.sheet_name,
            title=table.title,
            columns=table.columns,
            summary=f"{table.workbook_id} 的项目收入明细",
            embedding_text="项目 收入 年度",
        )
        for table in tables
    ]
    return {
        "input": InputPayload(user_query=query),
        "config": MainAgentConfig(
            retrieval_disambiguation_score_ratio=0.92,
            execution_mode="hybrid",
        ),
        "retrieval_hits": [
            RetrievalHit(table_id="sales_a", score=0.95),
            RetrievalHit(table_id="sales_b", score=0.92),
        ],
        "retrieved_table_cards": cards,
        "retrieved_tables": tables,
        "route_history": [],
    }


def test_close_candidates_require_user_selection() -> None:
    assessment = assess_retrieval_ambiguity(_state())

    assert assessment.required is True
    assert assessment.score_ratio == 0.9684
    assert [item.table_id for item in assessment.candidates] == [
        "sales_a",
        "sales_b",
    ]


def test_clear_score_gap_or_explicit_workbook_skips_selection() -> None:
    score_gap = _state()
    score_gap["retrieval_hits"][1] = RetrievalHit(table_id="sales_b", score=0.6)
    assert assess_retrieval_ambiguity(score_gap).required is False

    explicit = _state("请分析项目经营分析B.xlsx中的收入")
    assert assess_retrieval_ambiguity(explicit).required is False


def test_short_generic_candidate_name_does_not_count_as_explicit_workbook() -> None:
    state = _state("钢材建筑容量")
    state["retrieval_hits"] = [
        RetrievalHit(table_id="sales_a", score=0.9901),
        RetrievalHit(table_id="sales_b", score=0.9894),
        RetrievalHit(table_id="generic", score=0.845),
    ]
    state["retrieved_table_cards"].append(
        TableCard(
            table_id="generic",
            workbook_id="建筑容量.xlsx",
            sheet_name="Sheet2",
            title="建筑容量.xlsx",
            columns=["名称", "数值"],
            summary="建筑材料容量",
            embedding_text="建筑 容量 名称 数值",
        )
    )
    state["retrieved_tables"].append(
        TableIR(
            table_id="generic",
            workbook_id="建筑容量.xlsx",
            sheet_id="sheet-generic",
            sheet_name="Sheet2",
            cell_range="A1:B2",
            title="建筑容量.xlsx",
            columns=["名称", "数值"],
            rows=[{"名称": "纯铜板", "数值": 44.5}],
        )
    )

    assessment = assess_retrieval_ambiguity(state)

    assert assessment.required is True


def test_graph_interrupt_resumes_with_selected_table_only() -> None:
    builder = StateGraph(AgentState)
    builder.add_node("resolve", resolve_retrieval_ambiguity)
    builder.add_edge(START, "resolve")
    builder.add_edge("resolve", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "selection-test"}}

    first_chunks = list(graph.stream(_state(), config=config, stream_mode="updates"))
    assert list(first_chunks[-1]) == ["__interrupt__"]
    interrupt_value = first_chunks[-1]["__interrupt__"][0].value
    assert len(interrupt_value["candidates"]) == 2

    resumed = list(
        graph.stream(
            Command(resume={"selected_table_id": "sales_b"}),
            config=config,
            stream_mode="updates",
        )
    )
    update = resumed[-1]["resolve"]
    assert [hit.table_id for hit in update["retrieval_hits"]] == ["sales_b"]
    assert [table.table_id for table in update["retrieved_tables"]] == ["sales_b"]
    assert update["retrieval_disambiguation"].resolution == "user_selected"


def test_model_plan_can_request_source_selection() -> None:
    state = _state()
    state["query_spec"] = QuerySpec(
        operation="lookup",
        source_action="ask_user_select_table",
        source_question="你要查询 A 版还是 B 版项目经营表？",
        source_candidate_table_ids=["sales_a", "sales_b"],
        confidence=0.8,
    )

    update = plan_react_action(state)

    assert update["pending_action"].tool_name == "ask_user_select_table"
    assert update["pending_action"].args["candidate_table_ids"] == [
        "sales_a",
        "sales_b",
    ]


def test_model_source_interrupt_resumes_as_observation_without_dropping_top_k() -> None:
    builder = StateGraph(AgentState)
    builder.add_node("execute", execute_react_action)
    builder.add_edge(START, "execute")
    builder.add_edge("execute", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "model-selection-test"}}
    state = _state()
    state["pending_action"] = ReActAction(
        tool_name="ask_user_select_table",
        rationale="A and B are both plausible sources.",
        args={
            "question": "你要查询 A 版还是 B 版项目经营表？",
            "candidate_table_ids": ["sales_a", "sales_b"],
        },
    )

    first_chunks = list(graph.stream(state, config=config, stream_mode="updates"))
    interrupt_value = first_chunks[-1]["__interrupt__"][0].value
    assert interrupt_value["decision_source"] == "planner"
    assert interrupt_value["question"] == "你要查询 A 版还是 B 版项目经营表？"

    resumed = list(
        graph.stream(
            Command(resume={"selected_table_id": "sales_b"}),
            config=config,
            stream_mode="updates",
        )
    )
    update = resumed[-1]["execute"]
    observation = update["tool_observations"][-1]
    assert observation.tool_name == "user_table_selection"
    assert observation.data["selected_table_id"] == "sales_b"
    assert update["query_spec"] is None
    assert update["user_intervention_count"] == 1
    saved = graph.get_state(config).values
    assert [table.table_id for table in saved["retrieved_tables"]] == [
        "sales_a",
        "sales_b",
    ]


def test_model_source_exploration_is_bounded_and_forces_replanning() -> None:
    state = _state()
    state["query_spec"] = QuerySpec(
        operation="lookup",
        source_action="explore_table",
        target_table_index=0,
        confidence=0.7,
    )

    planned = plan_react_action(state)
    assert planned["pending_action"].tool_name == "inspect_table"
    assert planned["pending_action"].args["purpose"] == "source_decision"

    inspected = execute_react_action({**state, **planned})
    assert inspected["query_spec"] is None
    assert inspected["tool_observations"][-1].data["purpose"] == "source_decision"

    unresolved = {
        **state,
        **inspected,
        "query_spec": state["query_spec"],
    }
    next_plan = plan_react_action(unresolved)
    assert next_plan["pending_action"].tool_name == "ask_clarification"


def test_failed_execution_returns_control_to_main_agent(monkeypatch) -> None:
    import tabrec_agent.integrations.qwen_planner as qwen_planner

    state = _state()
    state["query_spec"] = QuerySpec(
        operation="lookup",
        source_action="use_table",
        answer_instruction="请补充具体型号。",
        confidence=0.8,
        structural_confidence=0.8,
    )
    state["tool_observations"] = [
        ToolObservation(
            tool_name="spreadsheet_explorer",
            success=True,
            message="Inspected the likely table.",
        ),
        ToolObservation(
            tool_name="execute_table_plan",
            success=False,
            message="No rows matched.",
        ),
    ]
    monkeypatch.setattr(qwen_planner, "planner_available", lambda _config: True)
    monkeypatch.setattr(
        qwen_planner,
        "choose_main_agent_action",
        lambda *_args, **_kwargs: ReActAction(
            tool_name="inspect_region",
            rationale="The failed filter is not enough reason to ask the user.",
            args={"table_index": 0},
        ),
    )

    update = plan_react_action(state)

    assert update["pending_action"].tool_name == "inspect_region"
