from pathlib import Path

from openpyxl import Workbook

from tabrec_agent.exploration import run_spreadsheet_explorer
from tabrec_agent.exploration.skill import load_spreadsheet_explorer_skill
from tabrec_agent.exploration.tools import inspect_region, profile_grid, render_region
from tabrec_agent.nodes.react_loop import execute_react_action, plan_react_action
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


def test_coordinate_first_inspection_and_grid_profile_ignore_broken_table_ir():
    workbook_path = (
        Path(__file__).resolve().parents[1]
        / "benchmark/data/chinese/spreadsheet/职场通用 (30).xlsx"
    )
    table = TableIR(
        table_id="broken-horizontal-matrix",
        workbook_id=str(workbook_path),
        sheet_id="Sheet30",
        sheet_name="Sheet30",
        cell_range="A1:B13",
        columns=["项目", "摘要"],
        rows=[{"项目": "稻壳1", "摘要": "稻壳2"}],
        metadata={
            "resolved_path": str(workbook_path),
            "parser": "horizontal_matrix_header_v1",
            "parser_source": "rule_matrix",
        },
    )
    request = ExplorationRequest(
        user_query="哪个稻壳在哪个月的收入最高？",
        candidate_tables=[table],
        current_query_spec=QuerySpec(operation="compare", confidence=0.4),
    )

    inspected = inspect_region(request, {"table_index": 0})
    profiled = profile_grid(
        request,
        {
            "table_index": 0,
            "data_range": "B2:M16",
            "row_label_columns": ["A"],
            "column_header_rows": [1],
        },
    )

    assert inspected.data["used_range"] == "A1:M16"
    assert inspected.data["range"] == "A1:M16"
    assert inspected.data["table_ir_projection"]["range"] == "A1:B13"
    assert inspected.data["axis_snapshot"]["top_rows"][0]["cells"][0] == {
        "coordinate": "A1",
        "value": "姓名/月份",
    }
    assert profiled.success is True
    assert profiled.data["numeric_cell_count"] == 180
    assert profiled.data["maximum"] == {
        "coordinate": "H3",
        "value": 1592,
        "row_labels": {"A": "稻壳2"},
        "column_labels": {"1": "7月"},
    }
    assert profiled.data["structure_plan"] == {
        "sheet": "Sheet30",
        "used_range": "A1:M16",
        "data_range": "B2:M16",
        "row_label_columns": ["A"],
        "column_header_rows": [1],
        "orientation": "records_by_rows_and_columns",
    }


def test_explorer_subgraph_enforces_inspect_then_profiles_model_coordinates(
    tmp_path,
    monkeypatch,
):
    import tabrec_agent.exploration.graph as explorer_graph

    _, table = _workbook(tmp_path)
    request = ExplorationRequest(
        user_query="哪个班级总积分最高？",
        candidate_tables=[table],
        current_query_spec=QuerySpec(operation="compare", confidence=0.4),
    )

    def model_action(state):
        tools = [item.tool_name for item in state.get("observations", [])]
        if "profile_grid" not in tools:
            return ExplorerAction(
                tool_name="profile_grid",
                rationale="The source axes identify rows as classes and C as total score.",
                args={
                    "table_index": 0,
                    "data_range": "C3:C4",
                    "row_label_columns": ["A"],
                    "column_header_rows": [2],
                },
            )
        return ExplorerAction(
            tool_name="finish",
            rationale="Coordinate-bound evidence supports the plan.",
            args={
                "status": "resolved",
                "recommended_action": "keep_plan",
                "target_table_indices": [0],
                "confidence": 0.95,
                "reason": "The maximum is bound to a source cell and both axes.",
            },
        )

    monkeypatch.setattr(explorer_graph, "_EXPLORER_APP", None)
    monkeypatch.setattr(explorer_graph, "_model_action", model_action)
    report, observations, errors = explorer_graph.run_spreadsheet_explorer(
        request,
        MainAgentConfig(planner_provider="auto", explorer_max_steps=3),
    )

    assert [item.tool_name for item in observations] == [
        "inspect_region",
        "profile_grid",
    ]
    assert observations[-1].data["maximum"]["coordinate"] == "C3"
    assert observations[-1].data["maximum"]["row_labels"] == {
        "A": "x年级x班1"
    }
    assert report.recommended_action == "keep_plan"
    assert report.suggested_header_plan == {
        "sheet": "积分表",
        "used_range": "A1:C4",
        "data_range": "C3:C4",
        "row_label_columns": ["A"],
        "column_header_rows": [2],
        "orientation": "records_by_rows_and_columns",
    }
    assert errors == []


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


def test_main_react_node_runs_explorer_as_inline_react_tools(tmp_path):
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

    planned = plan_react_action(state)

    assert planned["pending_action"].tool_name == "inspect_region"
    assert "exploration_report" not in planned

    executed = execute_react_action({**state, **planned})
    next_state = {
        **state,
        **planned,
        **executed,
        "react_step": 2,
    }
    replanned = plan_react_action(next_state)

    assert replanned["pending_action"].tool_name == "replan"
    assert replanned["exploration_report"].recommended_action == "replan"
    assert executed["tool_observations"][-1].tool_name == "inspect_region"
    assert "explorer_skill_report:replan" in replanned["route_history"]


def test_inline_explorer_keeps_raw_observation_in_main_agent_state(tmp_path):
    _, table = _workbook(tmp_path)
    spec = _request(table).current_query_spec.model_copy(update={"confidence": 0.4})
    state = {
        "input": InputPayload(user_query="x年级x班1的班主任是谁"),
        "config": MainAgentConfig(
            planner_provider="rule",
            enable_visual_exploration=False,
        ),
        "retrieved_tables": [table],
        "query_spec": spec,
        "task_route": TaskRoute(operation="lookup"),
        "tool_observations": [],
        "explorer_observations": [],
        "route_history": [],
        "errors": [],
        "react_step": 1,
    }

    planned = plan_react_action(state)
    executed = execute_react_action({**state, **planned})

    observation = executed["tool_observations"][-1]
    assert observation.tool_name == "inspect_region"
    assert observation.data["source"] == "workbook"
    assert observation.data["axis_snapshot"]
    assert observation.data["explorer_skill"] is True
    assert not any(
        item.tool_name == "spreadsheet_explorer"
        for item in executed["tool_observations"]
    )


def test_repeated_identical_region_inspection_cannot_consume_another_step(
    tmp_path,
):
    import tabrec_agent.exploration.graph as explorer_graph

    _, table = _workbook(tmp_path)
    request = _request(table)
    state = {
        "request": request,
        "config": MainAgentConfig(
            planner_provider="rule",
            enable_visual_exploration=False,
        ),
        "observations": [
            ExplorerObservation(
                tool_name="inspect_region",
                success=True,
                message="Inspected A1:C4.",
                data={"range": "A1:C4"},
            )
        ],
        "render_count": 0,
    }

    normalized = explorer_graph._normalize_action(
        ExplorerAction(
            tool_name="inspect_region",
            rationale="Inspect the same region again.",
            args={"table_index": 0},
        ),
        state,
    )

    assert normalized.tool_name == "finish"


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


def test_repeated_unchanged_replans_force_visual_fallback(tmp_path, monkeypatch):
    import tabrec_agent.exploration.graph as explorer_graph

    _, table = _workbook(tmp_path)
    spec = _request(table).current_query_spec
    request = _request(table).model_copy(
        update={
            "previous_observations": [
                ToolObservation(
                    tool_name="replan",
                    success=True,
                    message="Replan retained the same plan.",
                    data={"query_spec": spec.model_dump()},
                ),
                ToolObservation(
                    tool_name="replan",
                    success=True,
                    message="Replan retained the same plan again.",
                    data={"query_spec": spec.model_dump()},
                ),
            ]
        }
    )
    actions = []
    monkeypatch.setattr(explorer_graph, "_EXPLORER_APP", None)
    monkeypatch.setattr(explorer_graph, "_visual_model_available", lambda config: True)
    monkeypatch.setattr(
        explorer_graph,
        "_model_action",
        lambda state: ExplorerAction(
            tool_name="finish",
            rationale="Model tried to finish without breaking the replan loop.",
            args={},
        ),
    )

    def fake_tool(action, request, config, observations, skill_prompt):
        actions.append(action.tool_name)
        if action.tool_name == "visual_inspect":
            return ExplorerObservation(
                tool_name="visual_inspect",
                success=True,
                message="Visual structure check completed.",
                data={
                    "status": "unresolved",
                    "recommended_action": "replan",
                    "target_table_indices": [0],
                    "confidence": 0.75,
                    "reason": "The previous plans ignored the visible axes.",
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
        request,
        MainAgentConfig(
            planner_provider="auto",
            explorer_max_steps=3,
            enable_visual_exploration=True,
        ),
    )

    assert actions == ["inspect_region", "render_region", "visual_inspect"]
    assert report.used_visual_inspection is True
    assert report.reason == "The previous plans ignored the visible axes."


def test_max_step_adds_one_out_of_budget_visual_recovery(tmp_path, monkeypatch):
    import tabrec_agent.exploration.graph as explorer_graph

    _, table = _workbook(tmp_path)
    actions = []
    monkeypatch.setattr(explorer_graph, "_EXPLORER_APP", None)
    monkeypatch.setattr(explorer_graph, "_visual_model_available", lambda config: True)
    monkeypatch.setattr(
        explorer_graph,
        "_model_action",
        lambda state: ExplorerAction(
            tool_name="search_cells",
            rationale="Use the final normal step without resolving structure.",
            args={"table_index": 0, "terms": ["班级"]},
        ),
    )

    def fake_tool(action, request, config, observations, skill_prompt):
        actions.append(action.tool_name)
        if action.tool_name == "visual_inspect":
            return ExplorerObservation(
                tool_name="visual_inspect",
                success=True,
                message="The forced render resolved the visible axes.",
                data={
                    "status": "resolved",
                    "recommended_action": "keep_plan",
                    "target_table_indices": [0],
                    "confidence": 0.9,
                    "reason": "The forced render resolved the visible axes.",
                },
            )
        return ExplorerObservation(
            tool_name=action.tool_name,
            success=True,
            message=f"{action.tool_name} completed",
            data={"image_path": "/tmp/max-step-render.png"}
            if action.tool_name == "render_region"
            else {},
        )

    monkeypatch.setattr(explorer_graph, "execute_explorer_tool", fake_tool)
    report, _, _ = explorer_graph.run_spreadsheet_explorer(
        _request(table),
        MainAgentConfig(
            planner_provider="auto",
            explorer_max_steps=2,
            enable_visual_exploration=True,
        ),
    )

    assert actions == [
        "inspect_region",
        "search_cells",
        "render_region",
        "visual_inspect",
    ]
    assert report.used_visual_inspection is True
    assert report.recommended_action == "keep_plan"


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
            ToolObservation(
                tool_name="spreadsheet_explorer",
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
