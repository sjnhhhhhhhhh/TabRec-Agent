from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_PIPELINE_ROOT = Path(
    "/Users/sjn/Intern/groupWork/MiMoTable-main/MiMoTable-main"
)


def run_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the protected Pipeline V1 against benchmark-provided workbooks."""

    pipeline_root = Path(
        payload.get("pipeline_root")
        or os.environ.get("TABREC_PIPELINE_V1_ROOT")
        or DEFAULT_PIPELINE_ROOT
    ).resolve()
    if not pipeline_root.exists():
        raise FileNotFoundError(f"Pipeline V1 root not found: {pipeline_root}")
    if str(pipeline_root) not in sys.path:
        sys.path.insert(0, str(pipeline_root))

    from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter
    from table_rag.cli import load_config
    from table_rag.schemas import ChunkHit, RetrievalResult, SheetHit, WorkbookHit
    from table_tasks import TaskSpec, route_task, select_executor
    from table_tasks.answer_synthesizer import synthesize_answer
    from table_tasks.llm_client import LLMClient
    from table_tasks.llm_planner import plan_question
    from table_tasks.plan_executor import execute_plan
    from table_tasks.schemas import TableIR as PipelineTableIR

    question = str(payload.get("question") or "").strip()
    workbook_paths = [str(Path(path).resolve()) for path in payload.get("workbook_paths", [])]
    if not question:
        raise ValueError("question is required")
    if not workbook_paths:
        raise ValueError("workbook_paths is required")

    started_at = time.monotonic()
    oracle_started = time.monotonic()
    oracle = MiMoRAGAdapter().load_oracle_workbooks(
        question,
        workbook_paths,
        max_tables=max(8, len(workbook_paths)),
    )
    tables, retrieval = _pipeline_inputs(
        oracle.tables,
        PipelineTableIR,
        ChunkHit,
        SheetHit,
        WorkbookHit,
        RetrievalResult,
        question,
    )
    preparation_ms = _elapsed_ms(oracle_started)

    config = load_config(str(pipeline_root / "configs" / "default.yaml"), pipeline_root)
    config.llm_provider = "dashscope"
    config.planner_model = "qwen-plus"
    config.api_timeout_seconds = 35
    config.api_max_retries = 2
    config.api_request_interval_seconds = 0.0

    llm_calls: list[dict[str, Any]] = []
    original_chat = LLMClient.chat
    LLMClient.chat = _instrumented_chat(llm_calls)  # type: ignore[method-assign]
    plan = None
    planner_error = None
    synthesis_error = None
    mode = "fallback_rule"
    phase_elapsed = {
        "preparation": preparation_ms,
        "planning": 0,
        "execution": 0,
        "synthesis": 0,
    }
    try:
        if payload.get("rule_only"):
            result, operation = _rule_fallback(
                question,
                tables,
                route_task,
                select_executor,
                TaskSpec,
            )
        else:
            planning_started = time.monotonic()
            try:
                plan = plan_question(config, question, retrieval, tables)
                phase_elapsed["planning"] = _elapsed_ms(planning_started)
                execution_started = time.monotonic()
                result = execute_plan(plan, question, tables)
                phase_elapsed["execution"] = _elapsed_ms(execution_started)
                operation = plan.operation
                mode = "llm_plan"
                synthesis_started = time.monotonic()
                try:
                    result = synthesize_answer(config, question, plan, result)
                except Exception as error:  # noqa: BLE001
                    synthesis_error = str(error)
                phase_elapsed["synthesis"] = _elapsed_ms(synthesis_started)
            except Exception as error:  # noqa: BLE001
                phase_elapsed["planning"] = _elapsed_ms(planning_started)
                planner_error = str(error)
                execution_started = time.monotonic()
                result, operation = _rule_fallback(
                    question,
                    tables,
                    route_task,
                    select_executor,
                    TaskSpec,
                )
                phase_elapsed["execution"] = _elapsed_ms(execution_started)
    finally:
        LLMClient.chat = original_chat  # type: ignore[method-assign]

    result_dict = _json_safe(result.to_dict())
    total_elapsed_ms = _elapsed_ms(started_at)
    response = {
        "backend": "pipeline_v1",
        "model": "qwen-plus",
        "mode": mode,
        "operation": operation,
        "candidate_answer": str(result_dict.get("answer") or ""),
        "query_spec": _json_safe(plan.to_dict()) if plan else None,
        "chart": _chart_payload(result_dict),
        "visualization_html": result_dict.get("visualization_html"),
        "selected_tables": [
            {
                "workbook": ir.workbook_path,
                "sheet": ir.sheet_name,
                "table_id": ir.table_id,
                "columns": list(df.columns),
            }
            for ir, df in tables
        ],
        "result_details": result_dict.get("details") or {},
        "planner_error": planner_error,
        "synthesis_error": synthesis_error,
        "performance": _performance(total_elapsed_ms, phase_elapsed, llm_calls),
    }
    return _json_safe(response)


def _pipeline_inputs(
    oracle_tables: list[Any],
    pipeline_table_ir: Any,
    chunk_hit: Any,
    sheet_hit: Any,
    workbook_hit: Any,
    retrieval_result: Any,
    question: str,
) -> tuple[list[tuple[Any, Any]], Any]:
    import pandas as pd

    tables = []
    grouped: OrderedDict[str, OrderedDict[str, list[Any]]] = OrderedDict()
    for rank, table in enumerate(oracle_tables):
        frame = pd.DataFrame(table.rows, columns=table.columns)
        data_start = int(table.metadata.get("data_start_row") or 1)
        row_end = data_start + max(len(frame) - 1, 0)
        ir = pipeline_table_ir(
            table_id=table.table_id,
            workbook_path=table.workbook_id,
            sheet_name=table.sheet_name,
            row_start=data_start,
            row_end=row_end,
            header=list(table.columns),
            preview_rows=frame.head(5).astype(str).values.tolist(),
            title=table.title,
        )
        tables.append((ir, frame))
        text = _table_context_text(table)
        hit = chunk_hit(
            chunk_id=table.table_id,
            workbook_path=table.workbook_id,
            sheet_name=table.sheet_name,
            row_start=data_start,
            row_end=row_end,
            score=max(0.001, 1.0 - rank * 0.01),
            text=text,
        )
        grouped.setdefault(table.workbook_id, OrderedDict()).setdefault(
            table.sheet_name, []
        ).append(hit)

    workbooks = []
    for workbook_rank, (workbook_path, sheets) in enumerate(grouped.items()):
        sheet_hits = []
        for sheet_rank, (sheet_name, chunks) in enumerate(sheets.items()):
            sheet_hits.append(
                sheet_hit(
                    sheet_name=sheet_name,
                    score=max(0.001, 1.0 - sheet_rank * 0.01),
                    chunks=chunks,
                )
            )
        workbooks.append(
            workbook_hit(
                workbook_path=workbook_path,
                score=max(0.001, 1.0 - workbook_rank * 0.01),
                sheets=sheet_hits,
            )
        )
    return tables, retrieval_result(query=question, workbooks=workbooks)


def _table_context_text(table: Any) -> str:
    preview = table.rows[:3]
    return (
        f"Workbook: {Path(table.workbook_id).name}\n"
        f"Sheet: {table.sheet_name}\n"
        f"Title: {table.title or ''}\n"
        f"Columns: {' | '.join(table.columns[:24])}\n"
        f"Preview: {json.dumps(preview, ensure_ascii=False, default=str)[:1600]}"
    )


def _rule_fallback(
    question: str,
    tables: list[tuple[Any, Any]],
    route_task: Any,
    select_executor: Any,
    task_spec: Any,
) -> tuple[Any, str]:
    operation = route_task(question)
    result = select_executor(operation).execute(
        task_spec(operation=operation, query=question),
        tables,
    )
    return result, operation


def _instrumented_chat(calls: list[dict[str, Any]]) -> Any:
    def chat(self: Any, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        api_key = getattr(self.config, "dashscope_api_key", "") or os.environ.get(
            "DASHSCOPE_API_KEY"
        )
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is required for Pipeline V1 benchmark")
        model = "qwen-plus"
        base_url = getattr(
            self.config,
            "dashscope_base_url",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).rstrip("/")
        request = Request(
            f"{base_url}/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": False,
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        purpose = _purpose(messages)
        started_at = time.monotonic()
        attempts = max(1, int(getattr(self.config, "api_max_retries", 2)))
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                with urlopen(
                    request,
                    timeout=int(getattr(self.config, "api_timeout_seconds", 35)),
                ) as response:
                    data = json.loads(response.read().decode("utf-8"))
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                prompt_tokens = _usage_int(usage, "prompt_tokens", "input_tokens")
                completion_tokens = _usage_int(
                    usage, "completion_tokens", "output_tokens"
                )
                calls.append(
                    {
                        "purpose": purpose,
                        "provider": "dashscope",
                        "model": model,
                        "elapsed_ms": _elapsed_ms(started_at),
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": _usage_int(usage, "total_tokens")
                        or prompt_tokens + completion_tokens,
                        "attempts": attempt + 1,
                        "success": True,
                    }
                )
                return str(data["choices"][0]["message"]["content"])
            except HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"Qwen HTTP {error.code}: {body[:500]}")
                if error.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (URLError, TimeoutError, KeyError, ValueError) as error:
                last_error = error
            if attempt + 1 < attempts:
                time.sleep(0.6 * (2**attempt))
        calls.append(
            {
                "purpose": purpose,
                "provider": "dashscope",
                "model": model,
                "elapsed_ms": _elapsed_ms(started_at),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "attempts": attempts,
                "success": False,
            }
        )
        raise RuntimeError(f"Pipeline V1 LLM request failed: {last_error}")

    return chat


def _purpose(messages: list[dict[str, str]]) -> str:
    text = " ".join(str(item.get("content") or "") for item in messages[:1]).lower()
    if "classify" in text:
        return "router"
    if "turn table execution" in text:
        return "answer_synthesis"
    return "planner"


def _performance(
    total_elapsed_ms: int,
    phase_elapsed: dict[str, int],
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt_tokens = sum(call["prompt_tokens"] for call in calls)
    completion_tokens = sum(call["completion_tokens"] for call in calls)
    return {
        "total_elapsed_ms": total_elapsed_ms,
        "phase_elapsed_ms": phase_elapsed,
        "llm": {
            "call_count": len(calls),
            "successful_calls": sum(bool(call["success"]) for call in calls),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": sum(call["total_tokens"] for call in calls),
            "calls": calls,
        },
        "token_scope": (
            "DashScope qwen-plus generation calls only; oracle workbook loading, "
            "embedding and reranking use no counted generation tokens."
        ),
    }


def _chart_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    details = result.get("details") if isinstance(result.get("details"), dict) else {}
    rows = details.get("rows") if isinstance(details.get("rows"), list) else []
    config = details.get("chart_config") if isinstance(details.get("chart_config"), dict) else {}
    chart_type = config.get("type") or (details.get("plan") or {}).get("chart_type")
    if not result.get("visualization_html") and not rows:
        return None
    return {
        "chart_type": chart_type,
        "x_column": details.get("x"),
        "y_column": details.get("y"),
        "title": config.get("title"),
        "rows": rows,
    }


def _usage_int(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        try:
            if usage.get(key) is not None:
                return max(0, int(usage[key]))
        except (TypeError, ValueError):
            continue
    return 0


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            result = run_request(json.loads(line))
            response = {"ok": True, "result": result}
        except Exception as error:  # noqa: BLE001
            response = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
            }
        print(json.dumps(response, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
