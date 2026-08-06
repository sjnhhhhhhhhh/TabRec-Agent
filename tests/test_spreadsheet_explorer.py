from pathlib import Path

from openpyxl import Workbook

from tabrec_agent.exploration import run_spreadsheet_explorer
from tabrec_agent.exploration.skill import load_spreadsheet_explorer_skill
from tabrec_agent.exploration.tools import inspect_region, render_region
from tabrec_agent.nodes.react_loop import INLINE_EXPLORER_TOOLS, plan_react_action
from tabrec_agent.schemas import (
    ExplorationRequest,
    InputPayload,
    MainAgentConfig,
    ExplorerAction,
    ExplorerObservation,
    QuerySpec,
    TableIR,
    TaskRoute,
    ToolObservation,
)


def _workbook(tmp_path: Path) -> tuple[Path, TableIR]:
    path = tmp_path / "sports.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "积分表"
    sheet.merge_cells("A1:C1")
    sheet["A1"] = "田径运动会积分表"
    sheet.append(["班级名称", "班主任", "总积分"])
    sheet.append(["x年级x班1", "唐娜", 28])
    sheet.append(["x年级x班2", "韩磊", 24])
    workbook.save(path)
    return path, TableIR(
        table_id="sports:积分表",
        workbook_id=str(path),
        sheet_id="积分表",
        sheet_name="积分表",
        cell_range="A1:C4",
        title="田径运动会积分表",
        columns=["班级名称", "班主任", "总积分"],
        rows=[
            {"班级名称": "x年级x班1", "班主任": "唐娜", "总积分": 28},
            {"班级名称": "x年级x班2", "班主任": "韩磊", "总积分": 24},
        ],
        metadata={"data_start_row": 3, "resolved_path": str(path)},
    )


def _request(table: TableIR, *, parser_issues: list[str] | None = None):
    return ExplorationRequest(
        user_query="x年级x班1的班主任是谁",
        candidate_tables=[table],
        current_query_spec=QuerySpec(
            operation="lookup",
            target_table_index=0,
            answer_columns=["班主任"],
            value_column="班主任",
            filter_conditions=[
                {
                    "column": "班级名称",
                    "operator": "==",
                    "value": "x年级x班1",
                }
            ],
            confidence=0.9,
        ),
        parser_issues=parser_issues or [],
    )


def test_skill_is_independent_read_only_policy():
    skill = load_spreadsheet_explorer_skill()
    assert "Never modify" in skill
    assert "render_region" in skill
    assert "not to answer the user directly" in skill


def test_inspect_and_render_region_from_source_workbook(tmp_path):
    _, table = _workbook(tmp_path)
    request = _request(table)

    inspected = inspect_region(request, {"table_index": 0, "range": "A1:C4"})
    assert inspected.success is True
    assert inspected.data["merged_ranges"] == ["A1:C1"]
    assert any(
        cell["value"] == "唐娜"
        for row in inspected.data["rows"]
        for cell in row["cells"]
    )

    rendered = render_region(request, {"table_index": 0, "range": "A1:C4"})
    assert rendered.success is True
    image_path = Path(rendered.data["image_path"])
    assert image_path.exists()
    assert image_path.stat().st_size > 0


def test_rule_explorer_keeps_a_supported_plan_without_visual_call(tmp_path):
    _, table = _workbook(tmp_path)
    report, observations, errors = run_spreadsheet_explorer(
        _request(table),
        MainAgentConfig(
            planner_provider="rule",
            enable_visual_exploration=True,
            explorer_max_steps=3,
        ),
    )

    assert report.status == "resolved"
    assert report.recommended_action == "keep_plan"
    assert report.used_visual_inspection is False
    assert [item.tool_name for item in observations] == ["inspect_region"]
    assert errors == []


def test_parser_issue_returns_replan_when_visual_model_is_unavailable(tmp_path):
    _, table = _workbook(tmp_path)
    report, observations, errors = run_spreadsheet_explorer(
        _request(table, parser_issues=["mostly_generic_columns"]),
        MainAgentConfig(planner_provider="rule", explorer_max_steps=3),
    )

    assert report.status == "unresolved"
    assert report.recommended_action == "replan"
    assert report.used_visual_inspection is False
    assert [item.tool_name for item in observations] == ["inspect_region"]
    assert errors == []


def test_main_react_node_invokes_explorer_and_uses_its_report(tmp_path):
    _, table = _workbook(tmp_path)
    spec = _request(table).current_query_spec.model_copy(update={"confidence": 0.4})
    state = {
        "input": InputPayload(user_query="x年级x班1的班主任是谁"),
        "config": MainAgentConfig(
            planner_provider="rule",
            enable_visual_exploration=False,
        ),
        "retrieved_tables": [table],
        "retrieved_table_cards": [],
        "query_spec": spec,
        "task_route": TaskRoute(operation="lookup"),
        "tool_observations": [],
        "route_history": [],
        "errors": [],
        "react_step": 1,
    }

    updates = plan_react_action(state)

    # The explorer is interleaved one step at a time into the main loop rather
    # than run to completion inline, so a low-confidence plan yields the
    # explorer's next inspection tool, chosen by the explorer skill.
    assert updates["pending_action"].tool_name in INLINE_EXPLORER_TOOLS
    action = updates["pending_action"].tool_name
    assert f"explorer_skill:{action}" in updates["route_history"]
    assert f"plan_action:{action}" in updates["route_history"]


def test_visual_uncertainty_forces_inspect_render_visual_sequence(
    tmp_path,
    monkeypatch,
):
    import tabrec_agent.exploration.graph as explorer_graph

    _, table = _workbook(tmp_path)
    actions = []

    monkeypatch.setattr(explorer_graph, "_EXPLORER_APP", None)
    monkeypatch.setattr(explorer_graph, "_visual_model_available", lambda config: True)
    monkeypatch.setattr(
        explorer_graph,
        "_model_action",
        lambda state: ExplorerAction(
            tool_name="finish",
            rationale="Model tried to finish early.",
            args={},
        ),
    )

    def fake_tool(action, request, config, observations, skill_prompt):
        actions.append(action.tool_name)
        if action.tool_name == "visual_inspect":
            return ExplorerObservation(
                tool_name="visual_inspect",
                success=True,
                message="Rows represent classes and the teacher is an attribute.",
                data={
                    "status": "clarify",
                    "recommended_action": "clarify",
                    "target_table_indices": [0],
                    "premise_conflict": "Rows represent classes, not students.",
                    "evidence": [{"range": "A2:C4", "source": "visual"}],
                    "confidence": 0.94,
                    "reason": "The rendered headers establish the row entity.",
                },
            )
        return ExplorerObservation(
            tool_name=action.tool_name,
            success=True,
            message=f"{action.tool_name} completed",
            data={"image_path": "/tmp/mock.png"}
            if action.tool_name == "render_region"
            else {},
        )

    monkeypatch.setattr(explorer_graph, "execute_explorer_tool", fake_tool)
    report, _, _ = explorer_graph.run_spreadsheet_explorer(
        _request(table, parser_issues=["mostly_generic_columns"]),
        MainAgentConfig(
            planner_provider="auto",
            explorer_max_steps=3,
            enable_visual_exploration=True,
        ),
    )

    assert actions == ["inspect_region", "render_region", "visual_inspect"]
    assert report.recommended_action == "clarify"
    assert report.used_visual_inspection is True
    assert report.premise_conflict == "Rows represent classes, not students."


def test_low_confidence_after_explorer_replan_clarifies_without_second_exploration(
    tmp_path,
):
    _, table = _workbook(tmp_path)
    request = _request(table)
    report, _, _ = run_spreadsheet_explorer(
        request.model_copy(
            update={
                "current_query_spec": request.current_query_spec.model_copy(
                    update={"confidence": 0.4}
                )
            }
        ),
        MainAgentConfig(
            planner_provider="rule",
            enable_visual_exploration=False,
        ),
    )
    state = {
        "input": InputPayload(user_query=request.user_query),
        "config": MainAgentConfig(planner_provider="rule"),
        "retrieved_tables": [table],
        "query_spec": request.current_query_spec.model_copy(update={"confidence": 0.4}),
        "task_route": TaskRoute(operation="lookup"),
        "exploration_report": report,
        "tool_observations": [
            # The explorer reports under the tool it actually ran, and its
            # report has already been folded into the plan.
            ToolObservation(
                tool_name="inspect_region",
                success=False,
                message=report.reason,
            ),
            ToolObservation(
                tool_name="exploration_report_applied",
                success=False,
                message=report.reason,
            ),
            ToolObservation(
                tool_name="replan",
                success=True,
                message="Replan retained a low-confidence plan.",
            ),
        ],
        "route_history": [],
        "errors": [],
        "react_step": 2,
    }

    updates = plan_react_action(state)

    assert updates["pending_action"].tool_name == "ask_clarification"
    assert "explorer_observations" not in updates
