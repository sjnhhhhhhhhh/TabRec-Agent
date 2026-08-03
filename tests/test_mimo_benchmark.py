from pathlib import Path

from openpyxl import Workbook

from benchmark.mimo_adapter import (
    DEFAULT_VALIDATION_SET,
    case_to_payload,
    load_cases,
)
from benchmark import mimo_evaluator
from benchmark.mimo_evaluator import (
    _expected_chart_type,
    judge_text_answer,
    score_visualization,
)
from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter


def test_selected_validation_set_has_75_non_edit_cases():
    cases = load_cases(DEFAULT_VALIDATION_SET)

    assert len(cases) == 75
    assert all("Edit" not in case.meta_operation_list for case in cases)
    assert {case.category for case in cases} == {
        "Lookup",
        "Calculate",
        "Compare",
        "Reasoning",
        "Visualize",
    }


def test_case_payload_contains_resolved_oracle_workbooks():
    case = load_cases(
        DEFAULT_VALIDATION_SET,
        categories={"Lookup"},
        languages={"chinese"},
        limit=1,
    )[0]

    payload = case_to_payload(case)

    assert payload.index_name == "mimo_oracle"
    assert payload.benchmark_id == case.validation_id
    assert payload.oracle_workbook_paths
    assert all(Path(path).is_file() for path in payload.oracle_workbook_paths)


def test_oracle_loader_reads_all_sheets_without_global_index(tmp_path):
    workbook_path = tmp_path / "oracle.xlsx"
    workbook = Workbook()
    first = workbook.active
    first.title = "人员"
    first.append(["姓名", "部门"])
    first.append(["张伟", "研发"])
    second = workbook.create_sheet("销售")
    second.append(["月份", "金额"])
    second.append(["1月", 100])
    workbook.save(workbook_path)

    result = MiMoRAGAdapter(root=tmp_path).load_oracle_workbooks(
        "1月销售金额是多少",
        [str(workbook_path)],
    )

    assert len(result.tables) == 2
    assert {table.sheet_name for table in result.tables} == {"人员", "销售"}
    assert all(table.metadata["oracle_workbook"] for table in result.tables)
    assert result.tables[0].sheet_name == "销售"


def test_visualization_score_is_explicitly_structural():
    record = {
        "validation_id": "chart_1",
        "question": "画出每个月销售额的饼图",
        "chart": {
            "chart_type": "pie",
            "x_column": "月份",
            "y_column": "销售额",
            "rows": [{"月份": "1月", "销售额": 100}],
        },
        "reference_outputs": ["reference.jpg"],
    }

    score = score_visualization(record)

    assert _expected_chart_type(record["question"]) == "pie"
    assert score["score"] == 1.0
    assert score["strict_correct"] is None
    assert score["method"] == "chart_structure"


def test_visualization_with_wrong_explicit_type_is_not_structural_pass():
    score = score_visualization(
        {
            "validation_id": "chart_wrong_type",
            "question": "画出每个月销售额的面积图",
            "chart": {
                "chart_type": "line",
                "x_column": "月份",
                "y_column": "销售额",
                "rows": [{"月份": "1月", "销售额": 100}],
            },
        }
    )

    assert score["score"] == 0.75
    assert score["label"] == "structural_fail"


def test_text_judge_parses_structured_correctness(monkeypatch):
    monkeypatch.setattr(
        mimo_evaluator,
        "chat_with_qwen",
        lambda *_args, **_kwargs: (
            '{"label":"correct","score":1,"reason":"关键实体一致"}'
        ),
    )

    result = judge_text_answer(
        {
            "validation_id": "lookup_1",
            "category": "Lookup",
            "question": "编号8-1的机械名称是什么？",
            "gold_answer": "电动单级离心清水泵",
            "candidate_answer": "机械名称是电动单级离心清水泵。",
        }
    )

    assert result["label"] == "correct"
    assert result["score"] == 1.0
    assert result["strict_correct"] is True
