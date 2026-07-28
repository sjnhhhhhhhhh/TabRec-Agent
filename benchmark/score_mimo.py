from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.mimo_evaluator import judge_text_answer, score_visualization


def main() -> None:
    args = _parse_args()
    predictions = _latest_records(_read_jsonl(args.predictions))
    if args.category:
        predictions = [
            item for item in predictions if item.get("category") in args.category
        ]
    if args.validation_id:
        predictions = [
            item
            for item in predictions
            if item.get("validation_id") in args.validation_id
        ]
    limit = None if args.run_all else args.limit
    predictions = predictions[:limit] if limit is not None else predictions

    completed = {
        str(item.get("validation_id"))
        for item in _read_jsonl(args.output)
        if item.get("status") == "scored"
    }
    pending = [
        item
        for item in predictions
        if item.get("status") == "completed"
        and str(item.get("validation_id")) not in completed
    ]

    if args.dry_run:
        text_calls = sum(item.get("gold_answer") is not None for item in pending)
        print(
            json.dumps(
                {
                    "selected": len(pending),
                    "estimated_text_judge_calls": 0 if args.no_llm else text_calls,
                    "visual_structural_scores": len(pending) - text_calls,
                    "already_scored": len(completed),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(pending, start=1):
        validation_id = record.get("validation_id")
        if args.no_llm and record.get("gold_answer") is not None:
            print(f"[{index}/{len(pending)}] skip text case {validation_id}", flush=True)
            continue
        print(f"[{index}/{len(pending)}] score {validation_id}", flush=True)
        try:
            if record.get("gold_answer") is None:
                evaluation = score_visualization(record)
            else:
                evaluation = judge_text_answer(record)
            evaluation["status"] = "scored"
        except Exception as error:  # noqa: BLE001
            evaluation = {
                "validation_id": validation_id,
                "category": record.get("category"),
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
        _append_jsonl(args.output, evaluation)

    scores = _latest_records(_read_jsonl(args.output))
    summary = _summary(scores, args.predictions)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score saved MiMoTable predictions without rerunning the Agent."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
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
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Only compute zero-cost visualization structure scores.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.output is None:
        args.output = args.predictions.with_name(
            f"{args.predictions.stem}.scored.jsonl"
        )
    return args


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _latest_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest = {}
    for record in records:
        latest[str(record.get("validation_id"))] = record
    return list(latest.values())


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def _summary(scores: list[dict[str, Any]], predictions: Path) -> dict[str, Any]:
    valid = [
        item
        for item in scores
        if item.get("status") == "scored" and isinstance(item.get("score"), (int, float))
    ]
    text_scores = [
        item for item in valid if item.get("method") == "qwen_text_judge"
    ]
    chart_scores = [
        item for item in valid if item.get("method") == "chart_structure"
    ]
    judge_tokens = sum(
        item.get("judge_metrics", {}).get("llm", {}).get("total_tokens", 0)
        for item in valid
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "predictions": str(predictions),
        "records": len(scores),
        "scored": len(valid),
        "errors": sum(item.get("status") == "error" for item in scores),
        "labels": dict(Counter(item.get("label") for item in valid)),
        "text": {
            "count": len(text_scores),
            "mean_score": _mean_score(text_scores),
            "strict_accuracy": (
                sum(bool(item.get("strict_correct")) for item in text_scores)
                / len(text_scores)
                if text_scores
                else 0
            ),
        },
        "visualization": {
            "count": len(chart_scores),
            "mean_structural_score": _mean_score(chart_scores),
            "note": "Do not combine this structural score with text accuracy.",
        },
        "judge_total_tokens": judge_tokens,
    }


def _mean_score(items: list[dict[str, Any]]) -> float:
    return (
        round(statistics.fmean(float(item["score"]) for item in items), 4)
        if items
        else 0
    )


if __name__ == "__main__":
    main()
