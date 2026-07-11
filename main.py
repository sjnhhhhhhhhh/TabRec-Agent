import json
from pathlib import Path

from tabrec_agent.main_agent import MainAgent
from tabrec_agent.schemas import InputPayload


def main() -> None:
    input_path = Path("examples/mock_input.json")
    payload = InputPayload.model_validate_json(input_path.read_text(encoding="utf-8"))

    agent = MainAgent()
    final_answer = agent.answer(payload)
    print(json.dumps(final_answer.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
