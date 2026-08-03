from tabrec_agent.integrations.qwen_planner import (
    _build_prompt,
    _strip_preloaded_imports,
)
from tabrec_agent.planner_skill import load_planner_execution_strategy_skill
from tabrec_agent.schemas import TableIR


def test_execution_strategy_skill_defines_semantic_capability_boundary():
    skill = load_planner_execution_strategy_skill()
    normalized = " ".join(skill.split())

    assert "semantic capability decision" in normalized
    assert "not a keyword classifier" in normalized
    assert "ranking occurs after aggregation" in normalized
    assert "source_action=explore_table" in skill
    assert "assign the final value to `result`" in skill
    assert "dataframe_steps=[]" in skill
    assert "Never invent a new `dataframe_steps`" in skill


def test_planner_prompt_embeds_execution_strategy_skill():
    prompt = _build_prompt(
        "哪个人在所有月份中的收入最高？",
        [
            TableIR(
                table_id="income:Sheet1",
                workbook_id="income.xlsx",
                sheet_id="Sheet1",
                sheet_name="Sheet1",
                cell_range="A1:C3",
                columns=["姓名", "1月", "2月"],
                rows=[{"姓名": "稻壳1", "1月": 500, "2月": 200}],
            )
        ],
        [],
        operation_hint="compare",
        observations=[],
        repair_feedback="",
    )

    assert "<execution_strategy_skill>" in prompt
    assert "not a keyword classifier" in prompt
    assert 'execution_strategy="pandas_sandbox"' in prompt


def test_planner_prompt_explains_named_entity_growth_anchors():
    prompt = _build_prompt(
        "唐娜班比罗瑞班积分高百分之多少？",
        [
            TableIR(
                table_id="sports:Sheet1",
                workbook_id="sports.xlsx",
                sheet_id="Sheet1",
                sheet_name="Sheet1",
                cell_range="A1:C3",
                columns=["班级", "班主任", "总积分"],
                rows=[{"班级": "1班", "班主任": "唐娜", "总积分": 29}],
            )
        ],
        [],
        operation_hint="compare",
        observations=[],
        repair_feedback="",
    )

    assert "A比B高百分之多少" in prompt
    assert "baseline_period=B" in prompt
    assert "target_period=A" in prompt


def test_redundant_preloaded_imports_are_removed_without_allowing_other_imports():
    code = _strip_preloaded_imports(
        "import pandas as pd\nimport numpy as np\nimport os\nresult = df.head(1)"
    )

    assert "pandas" not in code
    assert "numpy" not in code
    assert "import os" in code
