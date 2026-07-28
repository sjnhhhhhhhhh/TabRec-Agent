from pathlib import Path


SKILL_PATH = Path(__file__).resolve().parents[1] / "skills" / "spreadsheet_explorer.md"


def load_spreadsheet_explorer_skill() -> str:
    return SKILL_PATH.read_text(encoding="utf-8").strip()
