from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.mimo_adapter import (
    DEFAULT_VALIDATION_SET,
    MiMoCase,
    build_prediction_record,
    case_to_payload,
    load_cases,
    resolve_workbook_paths,
)
from tabrec_agent.runtime import execute_agent
from tabrec_agent.schemas import MainAgentConfig


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "mimo_oracle.jsonl"


def main() -> None:
    args = _parse_args()
    limit = None if args.run_all else args.limit
    cases = load_cases(
        args.dataset,
        categories=set(args.category or []),
        languages=set(args.language or []),
        validation_ids=set(args.validation_id or []),
        limit=limit,
    )
    completed_ids = _completed_ids(args.output) if args.resume else set()
    pending = [case for case in cases if case.validation_id not in completed_ids]

    if args.dry_run:
        _print_manifest(pending, completed_ids)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = _agent_config(args.rule_only, args.react_engine)
    print(f"react_engine={config.react_engine} trace={args.trace}", flush=True)
    new_records = []
    for index, case in enumerate(pending, start=1):
        print(
            f"[{index}/{len(pending)}] {case.validation_id} "
            f"{case.category}: {case.question[:72]}",
            flush=True,
        )
        try:
            state, performance = execute_agent(
                case_to_payload(case),
                config=config,
            )
            record = build_prediction_record(
                case,
                state,
                performance,
                include_trace=args.trace,
                trace_content_limit=args.trace_content_limit,
            )
        except Exception as error:  # noqa: BLE001
            record = _error_record(case, error)
            print(f"  error: {error}", flush=True)
            if args.fail_fast:
                _append_record(args.output, record)
                raise
        _append_record(args.output, record)
        new_records.append(record)
        print(
            "  "
            f"status={record['status']} "
            f"time={record.get('performance', {}).get('total_elapsed_ms', 0)}ms "
            f"tokens={record.get('performance', {}).get('llm', {}).get('total_tokens', 0)}",
            flush=True,
        )

    all_records = _latest_records(_read_records(args.output))
    summary = _build_summary(all_records, args)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary": str(summary_path),
                "new_records": len(new_records),
                "total_records": len(all_records),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run TabRec Agent on the selected MiMoTable non-Edit validation set "
            "with benchmark-provided oracle workbooks."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_VALIDATION_SET,
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--limit", type=int, help="Run at most N selected cases.")
    budget.add_argument(
        "--all",
        dest="run_all",
        action="store_true",
        help="Run all filtered cases. This can issue many paid model calls.",
    )
    parser.add_argument(
        "--category",
        action="append",
        choices=["Lookup", "Calculate", "Compare", "Reasoning", "Visualize"],
    )
    parser.add_argument(
        "--language",
        action="append",
        choices=["chinese", "english"],
    )
    parser.add_argument(
        "--validation-id",
        action="append",
        help="Run one or more exact validation IDs, for example chinese_101.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected manifest without calling the Agent.",
    )
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Disable all LLM calls for a zero-token plumbing smoke test.",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Do not skip validation IDs already present in the output file.",
    )
    parser.add_argument(
        "--react-engine",
        choices=["legacy", "langchain"],
        default="legacy",
        help=(
            "Engine under test. 'legacy' is the deterministic-plan graph that "
            "produced every existing result set; 'langchain' is the Pro ReAct "
            "agent. Recorded in each record as react_engine."
        ),
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help=(
            "Record the per-step tool trace in each record. Needed to inspect "
            "what the agent did after a failure; it makes the output much larger."
        ),
    )
    parser.add_argument(
        "--trace-content-limit",
        type=int,
        default=2000,
        help="Characters kept per tool result when --trace is set.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def _agent_config(rule_only: bool, react_engine: str) -> MainAgentConfig:
    # execute_agent only derives the engine when no config is passed, and this
    # runner always passes one, so the choice has to be set here.
    # Offline accuracy runs must not be cut off by the interactive wall-clock
    # budget: a case that times out would be scored as a wrong answer and would
    # silently depress the measured accuracy of whichever engine is slower.
    if not rule_only:
        return MainAgentConfig(
            react_engine=react_engine,
            request_deadline_seconds=None,
        )
    # The header parser reads its mode from the environment rather than the
    # config, so --rule-only has to disable it here to actually cost no tokens.
    os.environ["TABREC_HEADER_PARSER_MODE"] = "rule"
    return MainAgentConfig(
        react_engine=react_engine,
        planner_provider="rule",
        enable_llm_synthesis=False,
        enable_llm_review=False,
        request_deadline_seconds=None,
    )


def _completed_ids(path: Path) -> set[str]:
    return {
        str(record.get("validation_id"))
        for record in _read_records(path)
        if record.get("status") == "completed"
    }


def _read_records(path: Path) -> list[dict[str, Any]]:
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


def _append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def _error_record(case: MiMoCase, error: Exception) -> dict[str, Any]:
    return {
        "validation_id": case.validation_id,
        "language": case.language,
        "category": case.category,
        "question": case.question,
        "gold_answer": case.answer,
        "oracle_workbooks": [
            str(path) for path in resolve_workbook_paths(case)
        ],
        "candidate_answer": "",
        "status": "error",
        "error": f"{type(error).__name__}: {error}",
        "performance": {},
    }


def _print_manifest(cases: list[MiMoCase], completed_ids: set[str]) -> None:
    print(
        json.dumps(
            {
                "selected": len(cases),
                "already_completed": len(completed_ids),
                "estimated_agent_llm_calls": {
                    "minimum": len(cases) * 3,
                    "note": "Retries and ReAct exploration can increase this number.",
                },
                "cases": [
                    {
                        "validation_id": case.validation_id,
                        "category": case.category,
                        "language": case.language,
                        "workbooks": [
                            path.name for path in resolve_workbook_paths(case)
                        ],
                        "question": case.question,
                    }
                    for case in cases
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _build_summary(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    completed = [record for record in records if record.get("status") == "completed"]
    elapsed = [
        record.get("performance", {}).get("total_elapsed_ms", 0)
        for record in completed
    ]
    tokens = [
        record.get("performance", {}).get("llm", {}).get("total_tokens", 0)
        for record in completed
    ]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "mode": "mimo_oracle",
        "react_engine": args.react_engine,
        "records": len(records),
        "completed": len(completed),
        "errors": len(records) - len(completed),
        "category_counts": dict(Counter(record.get("category") for record in records)),
        "engine_counts": dict(
            Counter(record.get("react_engine", "unknown") for record in records)
        ),
        "performance": {
            "mean_elapsed_ms": round(statistics.fmean(elapsed), 2) if elapsed else 0,
            "p50_elapsed_ms": _percentile(elapsed, 0.50),
            "p95_elapsed_ms": _percentile(elapsed, 0.95),
            "total_tokens": sum(tokens),
            "mean_tokens": round(statistics.fmean(tokens), 2) if tokens else 0,
        },
        "note": "Predictions only. Run benchmark.score_mimo separately for answer scores.",
    }


def _percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return int(ordered[index])


if __name__ == "__main__":
    main()
