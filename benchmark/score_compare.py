from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmark.compare_report import BACKENDS, build_comparison_report
from benchmark.mimo_evaluator import judge_text_answer, score_visualization
from tabrec_agent.integrations.qwen_planner import _load_env_files
from tabrec_agent.schemas import MainAgentConfig


def main() -> None:
    args = _parse_args()
    _load_env_files()
    predictions = {
        backend: _by_id(_read_jsonl(args.output_dir / f"{backend}.jsonl"))
        for backend in BACKENDS
    }
    ids = list(
        dict.fromkeys(
            validation_id
            for backend in BACKENDS
            for validation_id in predictions[backend]
        )
    )
    if args.validation_id:
        wanted = set(args.validation_id)
        ids = [item for item in ids if item in wanted]
    if args.category:
        wanted_categories = set(args.category)
        ids = [
            item
            for item in ids
            if (
                predictions["pipeline_v1"].get(item)
                or predictions["langgraph_v2"].get(item, {})
            ).get("category")
            in wanted_categories
        ]
    if not args.run_all:
        ids = ids[: args.limit]

    completed = {
        backend: ({
            str(item.get("validation_id"))
            for item in _read_jsonl(args.output_dir / f"{backend}.scored.jsonl")
            if item.get("status") == "scored"
        } if args.resume else set())
        for backend in BACKENDS
    }
    pending_calls = sum(
        1
        for validation_id in ids
        for backend in BACKENDS
        if validation_id not in completed[backend]
        and predictions[backend].get(validation_id, {}).get("gold_answer") is not None
        and predictions[backend].get(validation_id, {}).get("status") == "completed"
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "cases": len(ids),
                    "backend_scores": len(ids) * len(BACKENDS),
                    "judge": "qwen-plus",
                    "estimated_text_judge_calls": 0 if args.no_llm else pending_calls,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    config = MainAgentConfig(
        planner_provider="dashscope",
        planner_model="qwen-plus",
    )
    for case_index, validation_id in enumerate(ids):
        order = list(BACKENDS)
        if case_index % 2:
            order.reverse()
        for backend in order:
            if validation_id in completed[backend]:
                continue
            prediction = predictions[backend].get(validation_id)
            if prediction is None:
                continue
            print(
                f"[{case_index + 1}/{len(ids)}] judge {backend} {validation_id}",
                flush=True,
            )
            try:
                if prediction.get("status") != "completed":
                    evaluation = _backend_error_score(prediction)
                elif prediction.get("gold_answer") is None:
                    evaluation = score_visualization(prediction)
                elif args.no_llm:
                    continue
                else:
                    evaluation = judge_text_answer(prediction, config=config)
                evaluation.update({"backend": backend, "status": "scored"})
            except Exception as error:  # noqa: BLE001
                evaluation = {
                    "validation_id": validation_id,
                    "category": prediction.get("category"),
                    "backend": backend,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            _append_jsonl(args.output_dir / f"{backend}.scored.jsonl", evaluation)

    report = build_comparison_report(args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score both MiMoTable backend predictions with the same qwen-plus judge."
    )
    parser.add_argument("output_dir", type=Path)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--limit", type=int)
    budget.add_argument("--all", dest="run_all", action="store_true")
    parser.add_argument(
        "--category",
        action="append",
        choices=["Lookup", "Calculate", "Compare", "Reasoning", "Visualize"],
    )
    parser.add_argument("--validation-id", action="append")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def _backend_error_score(prediction: dict[str, Any]) -> dict[str, Any]:
    visual = prediction.get("gold_answer") is None
    return {
        "validation_id": prediction.get("validation_id"),
        "category": prediction.get("category"),
        "method": "backend_error",
        "label": "error",
        "score": 0.0,
        "strict_correct": None if visual else False,
        "reason": prediction.get("error") or "Backend execution failed.",
        "judge_metrics": {},
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(item.get("validation_id")): item for item in records}


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        handle.flush()


if __name__ == "__main__":
    main()
