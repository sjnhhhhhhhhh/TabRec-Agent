from __future__ import annotations

import argparse
import json
import os
import selectors
import statistics
import subprocess
import sys
import time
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
    resolve_reference_outputs,
    resolve_workbook_paths,
)
from tabrec_agent.integrations.qwen_planner import _load_env_files
from tabrec_agent.runtime import execute_agent
from tabrec_agent.schemas import MainAgentConfig


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "mimo_compare"
BACKENDS = ("pipeline_v1", "langgraph_v2")


class CaseTimeoutAbort(BaseException):
    """Abort a case through broad planner fallback handlers."""


class PipelineV1Client:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str]
        self._start()

    def _start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "benchmark.pipeline_v1_worker"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def run(
        self,
        case: MiMoCase,
        rule_only: bool = False,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Pipeline V1 worker pipes are unavailable")
        request = {
            "question": case.question,
            "workbook_paths": [str(path) for path in resolve_workbook_paths(case)],
            "rule_only": rule_only,
        }
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        selector = selectors.DefaultSelector()
        selector.register(self.process.stdout, selectors.EVENT_READ)
        ready = selector.select(timeout=timeout_seconds)
        selector.close()
        if not ready:
            self.close()
            self._start()
            error = CaseTimeoutAbort(
                f"Pipeline V1 exceeded {timeout_seconds}s case timeout"
            )
            error.performance = {
                "total_elapsed_ms": timeout_seconds * 1000,
                "llm": {"usage_unknown_after_timeout": True},
            }
            raise error
        line = self.process.stdout.readline()
        if not line:
            code = self.process.poll()
            raise RuntimeError(f"Pipeline V1 worker exited unexpectedly: {code}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "Pipeline V1 worker failed"))
        return response["result"]

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


def main() -> None:
    args = _parse_args()
    _load_env_files()
    selected_backends = tuple(args.backend or BACKENDS)
    limit = None if args.run_all else args.limit
    cases = load_cases(
        args.dataset,
        categories=set(args.category or []),
        languages=set(args.language or []),
        validation_ids=set(args.validation_id or []),
        limit=limit,
    )
    if args.stratified_smoke:
        cases = _one_per_category(cases)

    if args.dry_run:
        _print_manifest(cases, selected_backends, args.output_dir)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = {
        backend: _completed_ids(_backend_path(args.output_dir, backend))
        if args.resume
        else set()
        for backend in selected_backends
    }
    pipeline_client = PipelineV1Client() if "pipeline_v1" in selected_backends else None
    try:
        for case_index, case in enumerate(cases):
            order = list(selected_backends)
            if case_index % 2:
                order.reverse()
            for backend in order:
                if case.validation_id in completed[backend]:
                    continue
                print(
                    f"[{case_index + 1}/{len(cases)}] {backend} "
                    f"{case.validation_id} {case.category}: {case.question[:68]}",
                    flush=True,
                )
                try:
                    if backend == "langgraph_v2":
                        record = _run_langgraph(
                            case,
                            args.rule_only,
                            max_llm_calls=args.max_llm_calls,
                            timeout_seconds=args.max_case_seconds,
                        )
                    else:
                        if pipeline_client is None:
                            raise RuntimeError("Pipeline V1 client was not started")
                        record = _run_pipeline(
                            case,
                            pipeline_client,
                            args.rule_only,
                            timeout_seconds=args.max_case_seconds,
                        )
                except (CaseTimeoutAbort, Exception) as error:  # noqa: BLE001
                    record = _error_record(case, backend, error)
                    print(f"  error: {error}", flush=True)
                    if args.fail_fast:
                        _append_record(_backend_path(args.output_dir, backend), record)
                        raise
                _append_record(_backend_path(args.output_dir, backend), record)
                performance = record.get("performance") or {}
                print(
                    "  "
                    f"status={record['status']} "
                    f"time={performance.get('total_elapsed_ms', 0)}ms "
                    f"tokens={(performance.get('llm') or {}).get('total_tokens', 0)}",
                    flush=True,
                )
    finally:
        if pipeline_client is not None:
            pipeline_client.close()

    for backend in selected_backends:
        path = _backend_path(args.output_dir, backend)
        summary = _prediction_summary(_latest_records(_read_records(path)), backend)
        path.with_suffix(".summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "backends": list(selected_backends),
                "cases": len(cases),
                "next": f"python -m benchmark.score_compare {args.output_dir} --all",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Pipeline V1 and LangGraph V2 on MiMoTable oracle workbooks."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_VALIDATION_SET)
    budget = parser.add_mutually_exclusive_group(required=False)
    budget.add_argument("--limit", type=int)
    budget.add_argument("--all", dest="run_all", action="store_true")
    parser.add_argument(
        "--stratified-smoke",
        action="store_true",
        help="Run one case from each of the five task categories.",
    )
    parser.add_argument("--backend", action="append", choices=BACKENDS)
    parser.add_argument(
        "--category",
        action="append",
        choices=["Lookup", "Calculate", "Compare", "Reasoning", "Visualize"],
    )
    parser.add_argument("--language", action="append", choices=["chinese", "english"])
    parser.add_argument("--validation-id", action="append")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rule-only", action="store_true")
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=8,
        help="Maximum generation calls for one LangGraph V2 case (default: 8).",
    )
    parser.add_argument(
        "--max-case-seconds",
        type=int,
        default=120,
        help="Hard wall-clock limit for one backend case (default: 120).",
    )
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--fail-fast", action="store_true")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    if not args.stratified_smoke and not args.run_all and args.limit is None:
        parser.error("specify --limit, --all, or --stratified-smoke")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.max_llm_calls < 1:
        parser.error("--max-llm-calls must be at least 1")
    if args.max_case_seconds < 1:
        parser.error("--max-case-seconds must be at least 1")
    return args


def _run_langgraph(
    case: MiMoCase,
    rule_only: bool,
    *,
    max_llm_calls: int = 8,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    config = MainAgentConfig(
        planner_model="qwen-plus",
        llm_max_calls_per_run=max_llm_calls,
    )
    if rule_only:
        config = config.model_copy(
            update={
                "planner_provider": "rule",
                "enable_llm_synthesis": False,
                "enable_llm_review": False,
            }
        )
    state, performance = _run_with_timeout(
        lambda: execute_agent(case_to_payload(case), config=config),
        timeout_seconds,
        "LangGraph V2",
    )
    record = build_prediction_record(case, state, performance)
    record.update(
        {
            "backend": "langgraph_v2",
            "model": "qwen-plus",
            "mode": "langgraph_react",
            "evaluation_mode": "mimo_oracle_agent_only",
        }
    )
    return record


def _run_pipeline(
    case: MiMoCase,
    client: PipelineV1Client,
    rule_only: bool,
    *,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    result = client.run(
        case,
        rule_only=rule_only,
        timeout_seconds=timeout_seconds,
    )
    return {
        "validation_id": case.validation_id,
        "language": case.language,
        "category": case.category,
        "question": case.question,
        "gold_answer": case.answer,
        "reference_outputs": resolve_reference_outputs(case),
        "oracle_workbooks": [str(path) for path in resolve_workbook_paths(case)],
        "candidate_answer": result.get("candidate_answer", ""),
        "operation": result.get("operation", "unknown"),
        "query_spec": result.get("query_spec"),
        "chart": result.get("chart"),
        "visualization_html": result.get("visualization_html"),
        "artifact_review": None,
        "selected_tables": result.get("selected_tables") or [],
        "route_history": [result.get("mode")],
        "errors": [
            value
            for value in (result.get("planner_error"), result.get("synthesis_error"))
            if value
        ],
        "performance": result.get("performance") or {},
        "status": "completed",
        "backend": "pipeline_v1",
        "model": "qwen-plus",
        "mode": result.get("mode"),
        "evaluation_mode": "mimo_oracle_agent_only",
        "metadata": {
            "table_type": case.table_type,
            "table_difficulty": case.table_difficulty,
            "question_difficulty": case.question_difficulty,
            "meta_operation_list": case.meta_operation_list,
        },
    }


def _run_with_timeout(callable_: Any, seconds: int, label: str) -> Any:
    import signal

    def handle_timeout(_signum: int, _frame: Any) -> None:
        raise CaseTimeoutAbort(f"{label} exceeded {seconds}s case timeout")

    previous = signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return callable_()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _error_record(case: MiMoCase, backend: str, error: BaseException) -> dict[str, Any]:
    return {
        "validation_id": case.validation_id,
        "language": case.language,
        "category": case.category,
        "question": case.question,
        "gold_answer": case.answer,
        "reference_outputs": resolve_reference_outputs(case),
        "oracle_workbooks": [str(path) for path in resolve_workbook_paths(case)],
        "candidate_answer": "",
        "status": "error",
        "error": f"{type(error).__name__}: {error}",
        "backend": backend,
        "model": "qwen-plus",
        "evaluation_mode": "mimo_oracle_agent_only",
        "performance": getattr(error, "performance", {}),
    }


def _one_per_category(cases: list[MiMoCase]) -> list[MiMoCase]:
    selected = OrderedCategoryCases()
    for case in cases:
        selected.add(case)
    return selected.values()


class OrderedCategoryCases:
    def __init__(self) -> None:
        self._cases: dict[str, MiMoCase] = {}

    def add(self, case: MiMoCase) -> None:
        if case.category not in self._cases:
            self._cases[case.category] = case

    def values(self) -> list[MiMoCase]:
        order = ["Lookup", "Calculate", "Compare", "Reasoning", "Visualize"]
        return [self._cases[item] for item in order if item in self._cases]


def _backend_path(output_dir: Path, backend: str) -> Path:
    return output_dir / f"{backend}.jsonl"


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def _prediction_summary(records: list[dict[str, Any]], backend: str) -> dict[str, Any]:
    completed = [item for item in records if item.get("status") == "completed"]
    elapsed = [int((item.get("performance") or {}).get("total_elapsed_ms", 0)) for item in completed]
    tokens = [int(((item.get("performance") or {}).get("llm") or {}).get("total_tokens", 0)) for item in completed]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "model": "qwen-plus",
        "mode": "mimo_oracle_agent_only",
        "records": len(records),
        "completed": len(completed),
        "errors": len(records) - len(completed),
        "category_counts": dict(Counter(item.get("category") for item in records)),
        "performance": {
            "mean_elapsed_ms": _mean(elapsed),
            "p50_elapsed_ms": _percentile(elapsed, 0.5),
            "p95_elapsed_ms": _percentile(elapsed, 0.95),
            "total_tokens": sum(tokens),
            "mean_tokens": _mean(tokens),
        },
    }


def _print_manifest(cases: list[MiMoCase], backends: tuple[str, ...], output_dir: Path) -> None:
    print(
        json.dumps(
            {
                "mode": "mimo_oracle_agent_only",
                "model": "qwen-plus",
                "cases": len(cases),
                "backend_runs": len(cases) * len(backends),
                "backends": list(backends),
                "output_dir": str(output_dir),
                "estimated_minimum_llm_calls": len(cases) * len(backends) * 3,
                "manifest": [
                    {
                        "validation_id": case.validation_id,
                        "category": case.category,
                        "language": case.language,
                        "workbooks": [path.name for path in resolve_workbook_paths(case)],
                    }
                    for case in cases
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _mean(values: list[int]) -> float:
    return round(statistics.fmean(values), 2) if values else 0.0


def _percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return int(ordered[round((len(ordered) - 1) * quantile)])


if __name__ == "__main__":
    main()
