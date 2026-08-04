from pathlib import Path


SKILL_PATH = (
    Path(__file__).resolve().parent
    / "skills"
    / "planner_execution_strategy.md"
)


def load_planner_execution_strategy_skill() -> str:
    return SKILL_PATH.read_text(encoding="utf-8").strip()
