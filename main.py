import argparse
import json
from pathlib import Path

from tabrec_agent.main_agent import MainAgent
from tabrec_agent.schemas import InputPayload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TabRec Agent LangGraph ReAct skeleton.")
    parser.add_argument(
        "--mode",
        choices=["react", "subagent", "direct"],
        default="react",
        help="react is the current single-agent loop. subagent/direct are legacy aliases.",
    )
    parser.add_argument(
        "--input",
        default="examples/mock_input.json",
        help="Path to an InputPayload JSON file.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    payload = InputPayload.model_validate_json(input_path.read_text(encoding="utf-8"))

    agent = MainAgent(mode=args.mode)
    final_answer = agent.answer(payload)
    print(json.dumps(final_answer.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
