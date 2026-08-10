from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import BaseModel

from tabrec_agent.runtime import execute_agent as _execute_agent
from tabrec_agent.schemas import (
    ConversationMessage,
    ConversationTurnContext,
    FinalAnswer,
    InputPayload,
)
from tabrec_agent.integrations.qwen_planner import _load_env_files
from tabrec_agent.knowledge_base import (
    KnowledgeBaseConflict,
    KnowledgeBaseError,
    KnowledgeBaseService,
    RAG_INDEX_SWAP_LOCK,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
_load_env_files()
KNOWLEDGE_BASE = KnowledgeBaseService()


def _conversation_history(value: Any) -> list[ConversationMessage]:
    if not isinstance(value, list):
        return []

    messages: list[ConversationMessage] = []
    for item in value[-8:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip()
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if role == "assistant":
            content = content.split("\n---\n", 1)[0].strip()
        messages.append(ConversationMessage(role=role, content=content[:1600]))
    return messages


def _conversation_contexts(value: Any) -> list[ConversationTurnContext]:
    if not isinstance(value, list):
        return []
    contexts = []
    for item in value[-3:]:
        if not isinstance(item, dict):
            continue
        try:
            contexts.append(ConversationTurnContext.model_validate(item))
        except (TypeError, ValueError):
            continue
    return contexts


class TabRecHandler(BaseHTTPRequestHandler):
    server_version = "TabRecAgent/0.1"

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/metrics":
            # Served on the application port rather than prometheus_client's own
            # start_http_server, so there is one port to expose and one place
            # where auth can later be applied.
            self._send_metrics()
            return

        if path == "/api/health":
            try:
                from tabrec_agent.integrations.mimo_rag import MiMoRAGAdapter
                from tabrec_agent.integrations.qwen_planner import planner_available
                from tabrec_agent.schemas import MainAgentConfig

                rag_available = MiMoRAGAdapter().available
                planner_config = MainAgentConfig()
                qwen_available = planner_available(planner_config)
            except Exception:  # noqa: BLE001
                rag_available = False
                qwen_available = False
            self._send_json(
                {
                    "status": "ok",
                    "retrieval": "available" if rag_available else "missing_index",
                    "llm": "qwen-plus" if qwen_available else "rule_fallback",
                    "planner_provider": "dashscope" if qwen_available else "rule",
                    "agent_graph": "langgraph_harness+selectable_react",
                    "react_engines": ["langchain", "legacy"],
                    "default_react_engine": (
                        "legacy"
                        if os.environ.get("TABREC_REACT_ENGINE", "langchain")
                        .strip()
                        .lower()
                        == "legacy"
                        else "langchain"
                    ),
                    "backend_version": "tabrec_v2",
                    "rag_root": str(MiMoRAGAdapter().root) if rag_available else "",
                    "rag_mode": os.environ.get("TABREC_RAG_MODE", "hybrid"),
                    "ingestion": "available" if KNOWLEDGE_BASE.root.exists() else "missing_root",
                }
            )
            return

        if path == "/api/knowledge":
            self._send_json(KNOWLEDGE_BASE.status())
            return

        if path.startswith("/api/knowledge/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            job = KNOWLEDGE_BASE.job(job_id)
            if job is None:
                self._send_json({"error": "job not found"}, status=404)
            else:
                self._send_json(job)
            return

        static_path = "/" if path == "/" else unquote(path)
        self._serve_static(static_path)

    def do_POST(self) -> None:
        self._stream_started = False
        parsed = urlsplit(self.path)
        path = parsed.path

        if path == "/api/knowledge/upload":
            self._upload_workbook(parse_qs(parsed.query))
            return
        if path == "/api/knowledge/reindex":
            try:
                self._send_json(KNOWLEDGE_BASE.submit_reindex(), status=202)
            except KnowledgeBaseConflict as error:
                self._send_json({"error": str(error)}, status=409)
            except KnowledgeBaseError as error:
                self._send_json({"error": str(error)}, status=400)
            return

        if path not in {"/api/ask", "/api/ask/stream"}:
            self._send_json({"error": "not found"}, status=404)
            return

        try:
            request_payload = self._read_json()
            requested_react_engine = _requested_react_engine(
                request_payload.get("react_engine")
            )
            resume_id = str(request_payload.get("request_id") or "").strip()
            selected_table_id = str(
                request_payload.get("selected_table_id") or ""
            ).strip()
            if resume_id:
                if not selected_table_id:
                    raise ValueError("selected_table_id is required when resuming")
                input_payload = None
            else:
                input_payload = self._input_payload(request_payload)
            if path == "/api/ask/stream":
                self._stream_answer(
                    input_payload,
                    thread_id=resume_id or None,
                    resume_value=(
                        {"selected_table_id": selected_table_id}
                        if resume_id
                        else None
                    ),
                    react_engine=requested_react_engine,
                )
            else:
                with RAG_INDEX_SWAP_LOCK:
                    state, performance = _execute_agent(
                        input_payload,
                        thread_id=resume_id or None,
                        resume_value=(
                            {"selected_table_id": selected_table_id}
                            if resume_id
                            else None
                        ),
                        react_engine=requested_react_engine,
                    )
                if state.get("pending_disambiguation"):
                    self._send_json(_disambiguation_response(state, performance))
                else:
                    self._send_json(_state_to_response(state, performance))
        except Exception as error:  # noqa: BLE001
            if path == "/api/ask/stream" and self._stream_started:
                self._send_stream_event({"type": "error", "message": str(error)})
                self.close_connection = True
            else:
                self._send_json({"error": str(error)}, status=500)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        return json.loads(raw or "{}")

    def _upload_workbook(self, query: dict[str, list[str]]) -> None:
        try:
            filename = (query.get("filename") or [""])[0]
            language = (query.get("language") or ["chinese"])[0]
            replace = (query.get("replace") or ["false"])[0].lower() in {
                "1",
                "true",
                "yes",
            }
            length = int(self.headers.get("Content-Length") or "0")
            if length > KNOWLEDGE_BASE.max_upload_bytes:
                raise KnowledgeBaseError(
                    f"文件超过 {round(KNOWLEDGE_BASE.max_upload_bytes / 1024 / 1024)} MB 限制。"
                )
            content = self.rfile.read(length) if length else b""
            job = KNOWLEDGE_BASE.submit_upload(
                filename,
                content,
                language=language,
                replace=replace,
            )
            self._send_json(job, status=202)
        except KnowledgeBaseConflict as error:
            self._send_json({"error": str(error)}, status=409)
        except (KnowledgeBaseError, ValueError) as error:
            self._send_json({"error": str(error)}, status=400)

    def _input_payload(self, payload: dict[str, Any]) -> InputPayload:
        question = (payload.get("question") or payload.get("user_query") or "").strip()
        if not question:
            raise ValueError("question is required")
        history = _conversation_history(payload.get("history"))
        contexts = _conversation_contexts(payload.get("turn_contexts"))
        return InputPayload(
            user_query=question,
            top_k=int(payload.get("top_k") or 3),
            index_name=payload.get("index_name") or "mimo_rag_index",
            conversation_id=str(payload.get("conversation_id") or "").strip() or None,
            conversation_history=history,
            conversation_contexts=contexts,
            react_engine=_requested_react_engine(payload.get("react_engine")),
        )

    def _stream_answer(
        self,
        payload: InputPayload | None,
        *,
        thread_id: str | None = None,
        resume_value: dict[str, str] | None = None,
        react_engine: Literal["legacy", "langchain"] | None = None,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self._stream_started = True
        self.close_connection = True

        if resume_value is None:
            self._send_stream_event(
                {
                    "type": "progress",
                    "index": 0,
                    "node": "retrieve_tables",
                    "detail": "正在检索 Excel 知识库中的候选表格",
                    "elapsed_ms": 0,
                }
            )
        else:
            self._send_stream_event(
                {
                    "type": "progress",
                    "index": 2,
                    "node": "user_table_selection",
                    "detail": "已收到数据源选择，正在携带这条 Observation 重新规划",
                    "elapsed_ms": 0,
                }
            )

        def emit_progress(
            node_name: str,
            update: dict[str, Any],
            live_state: dict[str, Any],
            elapsed_ms: int,
        ) -> None:
            event = _node_progress_event(
                node_name,
                update,
                live_state,
                elapsed_ms=elapsed_ms,
            )
            if event is not None:
                self._send_stream_event(event)

        with RAG_INDEX_SWAP_LOCK:
            live_state, performance = _execute_agent(
                payload,
                emit_progress,
                thread_id=thread_id,
                resume_value=resume_value,
                react_engine=react_engine,
            )
        elapsed_ms = performance["total_elapsed_ms"]
        if live_state.get("pending_disambiguation"):
            pending = _disambiguation_response(live_state, performance)
            self._send_stream_event(
                {
                    "type": "progress",
                    "index": 2,
                    "node": pending.get("kind", "table_selection"),
                    "detail": (
                        "Planner 判断多个数据源都可能影响答案，等待你确认"
                        if pending.get("decision_source") == "planner"
                        else "候选表格相关性接近，等待你确认数据来源"
                    ),
                    "elapsed_ms": elapsed_ms,
                }
            )
            self._send_stream_event(
                {
                    "type": "clarification",
                    **pending,
                    "elapsed_ms": elapsed_ms,
                }
            )
            self._send_stream_event(
                {
                    "type": "done",
                    "status": "awaiting_selection",
                    "elapsed_ms": elapsed_ms,
                }
            )
            return
        response = _state_to_response(live_state, performance)
        self._send_stream_event(
            {
                "type": "progress",
                "index": 4,
                "node": "complete",
                "detail": "任务完成",
                "elapsed_ms": elapsed_ms,
            }
        )
        self._send_stream_event(
            {
                "type": "result",
                "data": response,
                "elapsed_ms": elapsed_ms,
            }
        )
        self._send_stream_event({"type": "done", "elapsed_ms": elapsed_ms})

    def _send_stream_event(self, payload: dict[str, Any]) -> None:
        try:
            body = (
                json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n"
            ).encode("utf-8")
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _send_metrics(self) -> None:
        from tabrec_agent import prom_metrics
        from tabrec_agent.integrations import mimo_rag

        # Gauges that describe live occupancy have to be sampled at scrape time;
        # nothing else in the process has a reason to touch them.
        prom_metrics.set_retriever_slots_in_use(mimo_rag.retriever_slots_in_use())
        prom_metrics.set_ingestion_jobs(KNOWLEDGE_BASE.job_status_counts())

        body, content_type = prom_metrics.render()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, path: str) -> None:
        target = FRONTEND_DIR / ("index.html" if path == "/" else path.lstrip("/"))
        target = target.resolve()
        if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.exists():
            self._send_json({"error": "not found"}, status=404)
            return

        content_type = "text/plain; charset=utf-8"
        if target.suffix == ".html":
            content_type = "text/html; charset=utf-8"
        elif target.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif target.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        elif target.suffix == ".png":
            content_type = "image/png"
        elif target.suffix in {".jpg", ".jpeg"}:
            content_type = "image/jpeg"
        elif target.suffix == ".webp":
            content_type = "image/webp"

        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _node_progress_event(
    node_name: str,
    update: dict[str, Any],
    state: dict[str, Any],
    elapsed_ms: int,
) -> dict[str, Any] | None:
    detail = ""
    index = 2

    if node_name == "resolve_follow_up":
        decision = update.get("follow_up_decision")
        mode = getattr(decision, "mode", "new_task")
        index = 0
        detail = (
            "已判断为连续追问，将复用上一轮 Excel 数据源"
            if mode == "continue_source"
            else "需要扩展上一轮数据源，准备补充检索"
            if mode == "extend_source"
            else "已判断为新任务，准备检索知识库"
        )
    elif node_name == "retrieve_tables":
        hit_count = len(update.get("retrieval_hits") or [])
        table_count = len(update.get("retrieved_tables") or [])
        index = 1
        detail = f"已召回 {hit_count} 个结果、解析 {table_count} 张候选表，正在理解问题"
    elif node_name == "resolve_retrieval_ambiguity":
        resolution = update.get("retrieval_disambiguation")
        selected = getattr(resolution, "selected_table_id", None)
        index = 1
        detail = (
            "已按你的选择锁定候选表，正在理解问题"
            if selected
            else "召回结果不存在明显歧义，正在理解问题"
        )
    elif node_name == "route_intent":
        route = update.get("task_route")
        operation = getattr(route, "operation", "unknown")
        index = 1
        detail = f"已识别为 {operation} 任务，正在构建规划上下文"
    elif node_name == "build_rag_context":
        index = 1
        detail = "候选表上下文已构建，正在读取 Top K 候选的实际结构"
    elif node_name == "profile_source_candidates":
        inspections = update.get("candidate_inspections") or []
        index = 1
        detail = f"已读取 {len(inspections)} 张候选表的列、样例行和匹配证据"
    elif node_name == "select_source_with_react":
        decision = update.get("source_decision")
        selected_id = getattr(decision, "selected_table_id", None)
        index = 1
        detail = (
            "Source Selector 已依据表内证据锁定唯一数据源"
            if selected_id
            else "Source Selector 发现真实数据源歧义，等待确认"
        )
    elif node_name == "resolve_source_selection":
        index = 1
        detail = "已按你的选择锁定唯一数据源，准备执行分析"
    elif node_name == "create_pro_task_plan":
        plan = update.get("task_plan") or state.get("task_plan")
        step_count = len(getattr(plan, "steps", []) or [])
        index = 1
        if update.get("pro_execution_mode") == "direct":
            detail = "任务无需外围拆分，直接进入 ReAct 执行"
        else:
            detail = f"已生成 {step_count} 个业务里程碑，准备执行第一阶段"
    elif node_name == "mark_pro_stage_run":
        stage_run = update.get("pro_stage_runs") or state.get("pro_stage_runs") or 0
        index = 2
        detail = f"准备执行第 {stage_run} 个计划阶段的内部 ReAct"
    elif node_name == "run_pro_plan_stage":
        plan = update.get("task_plan") or state.get("task_plan")
        active = next(
            (
                step
                for step in (getattr(plan, "steps", []) or [])
                if getattr(step, "status", "") == "in_progress"
            ),
            None,
        )
        index = 2
        detail = (
            f"阶段执行中：{_compact_progress_text(getattr(active, 'description', ''))}"
            if active
            else "阶段内部 ReAct 正在执行"
        )
    elif node_name == "advance_pro_task_plan":
        plan = update.get("task_plan") or state.get("task_plan")
        completed = sum(
            getattr(step, "status", "") == "completed"
            for step in (getattr(plan, "steps", []) or [])
        )
        total = len(getattr(plan, "steps", []) or [])
        index = 3 if getattr(plan, "status", "") == "completed" else 2
        detail = f"计划进度 {completed}/{total}，正在确认下一阶段"
    elif node_name == "revise_pro_task_plan":
        index = 1
        detail = "当前阶段受阻，已保留完成结果并插入局部修复阶段"
    elif node_name == "mark_react_step":
        step = update.get("react_step") or state.get("react_step") or 1
        if state.get("query_spec"):
            index = 2
            detail = f"进入 Agent 第 {step} 步，正在根据 Observation 决定下一动作"
        else:
            index = 1
            detail = f"进入 Agent 第 {step} 步，正在规划任务"
    elif node_name == "plan_react_action":
        action = update.get("pending_action") or state.get("pending_action")
        tool_name = getattr(action, "tool_name", "unknown")
        index = 2
        detail = f"计划完成，下一动作：{tool_name}"
    elif node_name == "execute_react_action":
        observation = (update.get("tool_observations") or [])[-1:]
        if observation:
            item = observation[0]
            detail = _compact_progress_text(item.message)
            tool_name = item.tool_name
        else:
            action = state.get("pending_action")
            tool_name = getattr(action, "tool_name", "tool")
            detail = f"{tool_name} 已执行"
        index = 2
        detail = f"{tool_name}：{detail}"
    elif node_name == "langchain_react":
        observations = update.get("tool_observations") or []
        result = update.get("compute_result")
        index = 2
        detail = (
            f"ReAct 已完成 {len(observations)} 次工具观察，正在校验结果"
            if getattr(result, "success", False)
            else "ReAct 执行未收敛，正在准备修复"
        )
    elif node_name == "verify_langchain_react":
        verification = update.get("verification")
        passed = getattr(verification, "passed", False)
        index = 3 if passed else 2
        detail = (
            "ReAct 结果与图表协议校验通过，正在审查答案"
            if passed
            else f"ReAct 校验未通过：{_compact_progress_text(getattr(verification, 'reason', ''))}"
        )
    elif node_name == "verify":
        verification = update.get("verification")
        passed = getattr(verification, "passed", False)
        index = 3 if passed else 2
        detail = (
            "执行结果校验通过，正在生成答案"
            if passed
            else f"执行校验未通过：{_compact_progress_text(getattr(verification, 'reason', ''))}"
        )
    elif node_name == "synthesize":
        index = 3
        detail = "已整理可信事实，正在组织最终回答"
    elif node_name == "answer_agent":
        index = 3
        detail = "主 Agent 正在结合问题、证据和分析结果生成答案"
    elif node_name == "mark_review_step":
        step = update.get("review_step") or state.get("review_step") or 1
        index = 3
        detail = f"正在进行第 {step} 次结果审查"
    elif node_name == "review_output":
        review = update.get("artifact_review")
        passed = getattr(review, "passed", False)
        index = 3
        detail = (
            "答案、证据和图表审查通过"
            if passed
            else f"审查发现问题：{_compact_progress_text(getattr(review, 'reason', ''))}"
        )
    elif node_name == "prepare_answer_repair":
        index = 3
        detail = "正在根据审查意见重新组织答案"
    elif node_name == "prepare_output_repair":
        index = 1
        detail = "审查未通过，正在携带反馈重新规划任务"
    elif node_name == "prepare_langchain_retry":
        index = 2
        detail = "正在携带校验反馈继续 ReAct，而不是重做知识库召回"
    elif node_name == "prepare_pro_plan_retry":
        index = 2
        detail = "输出审查未通过，已重开受阻阶段并保留既有计划结构"
    else:
        return None

    event = {
        "type": "progress",
        "index": index,
        "node": node_name,
        "detail": detail,
        "elapsed_ms": elapsed_ms,
    }
    plan = update.get("task_plan") or state.get("task_plan")
    if plan is not None:
        event["task_plan"] = _dump(plan)
    return event


def _compact_progress_text(value: Any, limit: int = 88) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _requested_react_engine(
    value: Any,
) -> Literal["legacy", "langchain"] | None:
    if value in (None, ""):
        return None
    engine = str(value).strip().lower()
    if engine not in {"legacy", "langchain"}:
        raise ValueError("react_engine must be 'langchain' or 'legacy'")
    return engine


def _disambiguation_response(
    state: dict[str, Any],
    performance: dict[str, Any],
) -> dict[str, Any]:
    pending = dict(state.get("pending_disambiguation") or {})
    return {
        "status": "awaiting_selection",
        "request_id": performance.get("thread_id", ""),
        "kind": pending.get("kind", "table_selection"),
        "decision_source": pending.get("decision_source", "score"),
        "question": pending.get("question") or state["input"].user_query,
        "reason": pending.get("reason", "候选表格相关性接近，请确认数据来源。"),
        "score_ratio": pending.get("score_ratio"),
        "candidates": pending.get("candidates") or [],
        "allow_agent_continue": pending.get("allow_agent_continue", True),
        "retrieval": _retrieval_payload(state),
        "performance": performance,
    }


def _state_to_response(
    state: dict[str, Any],
    performance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    route = state.get("task_route")
    # The graph is supposed to always terminate through a node that writes an
    # answer, but indexing this directly turned any gap into KeyError, which the
    # frontend rendered to the user as "接口暂不可用：'final_answer'". A serving
    # layer should not fail because a state key is absent.
    final_answer = state.get("final_answer") or FinalAnswer(
        answer="没能得出可靠结论，请补充字段、口径或时间范围后重试。",
        confidence=0.0,
        warnings=["missing_final_answer"],
    )
    result = state.get("compute_result")
    table = _selected_table_from_state(state)
    react_engine = getattr(state.get("config"), "react_engine", "legacy")

    return {
        "mode": (
            "langgraph_langchain_react"
            if react_engine == "langchain"
            else "langgraph_legacy_planner"
        ),
        "react_engine": react_engine,
        "operation": getattr(route, "operation", "unknown"),
        "answer": final_answer.answer,
        # Verified row-level provenance. The frontend previously invented its own
        # "citations" from retrieval chunk ids because these never left the graph.
        "citations": _citation_payload(state),
        "turn_context": _turn_context_payload(state),
        "selected_table": _selected_table(table),
        "retrieval": _retrieval_payload(state),
        "task_route": _dump(route),
        "follow_up_decision": _dump(state.get("follow_up_decision")),
        "source_decision": _dump(state.get("source_decision")),
        "candidate_inspections": _dump(state.get("candidate_inspections") or []),
        "conversation_context_count": len(
            getattr(state.get("input"), "conversation_contexts", []) or []
        ),
        "query_spec": _dump(state.get("query_spec")),
        "task_plan": _dump(state.get("task_plan")),
        "tool_observations": _dump(state.get("tool_observations") or []),
        "route_history": state.get("route_history", []),
        "artifact_review": _dump(state.get("artifact_review")),
        "performance": performance or {},
        "result": {
            "answer": final_answer.answer,
            "success": getattr(result, "success", False) if result else False,
            "details": _result_details(state),
            "visualization_html": _visualization_html(state),
        },
    }


def _citation_payload(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Row-level citations, resolved to a workbook and sheet the user can open."""
    final = state.get("final_answer")
    citations = list(getattr(final, "citations", None) or [])
    if not citations:
        result = state.get("compute_result")
        citations = list(getattr(result, "cited_cells", None) or [])
    tables = {
        getattr(table, "table_id", ""): table
        for table in state.get("retrieved_tables") or []
    }
    payload: list[dict[str, Any]] = []
    for item in citations[:30]:
        table = tables.get(item.table_id)
        payload.append(
            {
                "table_id": item.table_id,
                "workbook": Path(getattr(table, "workbook_id", "")).name
                if table is not None
                else "",
                "sheet": getattr(table, "sheet_name", "") if table is not None else "",
                "row": item.row,
                "column": item.column,
                "value": item.value,
            }
        )
    return payload


def _selected_table(table: Any) -> dict[str, Any] | None:
    if table is None:
        return None
    return {
        "table_id": getattr(table, "table_id", ""),
        "workbook": getattr(table, "workbook_id", ""),
        "workbook_path": getattr(table, "workbook_id", ""),
        "sheet": getattr(table, "sheet_name", ""),
        "row_range": [0, max(len(getattr(table, "rows", [])) - 1, 0)],
        "columns": getattr(table, "columns", []),
    }


def _turn_context_payload(state: dict[str, Any]) -> dict[str, Any]:
    table = _selected_table_from_state(state)
    selected = _selected_table(table) or {}
    spec = state.get("query_spec")
    final = state.get("final_answer")
    route = state.get("task_route")
    return {
        "question": state["input"].user_query,
        "answer_summary": (getattr(final, "answer", "") or "")[:1200],
        "workbook_path": selected.get("workbook_path", ""),
        "sheet_name": selected.get("sheet", ""),
        "table_id": selected.get("table_id", ""),
        "operation": getattr(route, "operation", ""),
        "query_spec": _dump(spec) or {},
        "evidence_range": selected.get("row_range", []),
        "columns": selected.get("columns", []),
    }


def _retrieval_payload(state: dict[str, Any]) -> dict[str, Any]:
    cards = state.get("retrieved_table_cards") or []
    hits = {hit.table_id: hit for hit in state.get("retrieval_hits") or []}
    workbooks = []
    for card in cards:
        hit = hits.get(card.table_id)
        workbooks.append(
            {
                "workbook_name": card.workbook_id,
                "workbook_path": card.workbook_id,
                "score": getattr(hit, "score", 0.0),
                "sheets": [
                    {
                        "sheet_name": card.sheet_name,
                        "score": getattr(hit, "score", 0.0),
                        "chunks": [
                            {
                                "chunk_id": card.table_id,
                                "score": getattr(hit, "score", 0.0),
                                "sheet_name": card.sheet_name,
                                "row_start": 0,
                                "row_end": max(len(card.sample_rows) - 1, 0),
                                "text": card.summary,
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "query": state["input"].resolved_user_query or state["input"].user_query,
        "workbooks": workbooks,
    }


def _result_details(state: dict[str, Any]) -> dict[str, Any]:
    table = _selected_table_from_state(state)
    result = state.get("compute_result")
    observations = state.get("tool_observations") or []
    calculation = next(
        (
            item.data
            for item in reversed(observations)
            if item.tool_name in {"run_calculation", "run_pandas_sandbox"}
        ),
        {},
    )
    chart = next(
        (item.data for item in reversed(observations) if item.tool_name == "generate_chart"),
        {},
    )
    table_plan = next(
        (
            item.data
            for item in reversed(observations)
            if item.tool_name == "execute_table_plan"
        ),
        {},
    )
    calculation_evidence = calculation.get("evidence_rows") or []
    if calculation_evidence and not _has_source_provenance(calculation_evidence):
        calculation_evidence = []
    evidence_rows = (
        calculation_evidence
        or table_plan.get("rows")
        or _source_table_preview(table, limit=30)
    )
    return {
        "preview_rows": evidence_rows,
        "result_rows": (
            calculation.get("result_rows")
            or table_plan.get("result_rows")
            or chart.get("rows")
            or []
        ),
        "intermediate_steps": getattr(result, "intermediate_steps", []) if result else [],
        "calculation": _dump(calculation),
        "table_plan": _dump(table_plan),
        "chart": _dump(chart),
        "tool_observations": _dump(state.get("tool_observations") or []),
        "route_history": state.get("route_history", []),
    }


def _has_source_provenance(rows: list[dict[str, Any]]) -> bool:
    return bool(rows) and all(
        isinstance(row, dict)
        and row.get("_source_row") is not None
        and bool(row.get("_source_table_id"))
        for row in rows
    )


def _source_table_preview(table: Any, limit: int = 30) -> list[dict[str, Any]]:
    if table is None:
        return []
    data_start = int(getattr(table, "metadata", {}).get("data_start_row") or 1)
    table_id = str(getattr(table, "table_id", ""))
    return [
        {
            **row,
            "_source_row": row.get("_source_row", data_start + index),
            "_source_table_id": row.get("_source_table_id", table_id),
        }
        for index, row in enumerate(getattr(table, "rows", [])[:limit])
        if isinstance(row, dict)
    ]


def _visualization_html(state: dict[str, Any]) -> str | None:
    from tabrec_agent.charting import render_chart_html

    observations = state.get("tool_observations") or []
    chart_observation = next(
        (
            item
            for item in reversed(observations)
            if item.tool_name == "generate_chart" and item.success
        ),
        None,
    )
    if chart_observation is None:
        return None
    return render_chart_html(chart_observation.data)


def _selected_table_from_state(state: dict[str, Any]) -> Any:
    tables = state.get("retrieved_tables") or []
    if not tables:
        return None
    decision = state.get("source_decision")
    selected_id = getattr(decision, "selected_table_id", None)
    if selected_id:
        selected = next(
            (table for table in tables if table.table_id == selected_id),
            None,
        )
        if selected is not None:
            return selected
    spec = state.get("query_spec")
    index = getattr(spec, "target_table_index", 0) if spec else 0
    return tables[min(max(index, 0), len(tables) - 1)]


def _chart_html(chart_type: str, x_column: str, y_column: str, points: list[tuple[str, float]]) -> str:
    title = f"{y_column} by {x_column}"
    if chart_type in {"pie", "doughnut"}:
        svg = _pie_svg(points, doughnut=chart_type == "doughnut")
    elif chart_type == "radar":
        svg = _radar_svg(points)
    elif chart_type == "scatter":
        svg = _scatter_svg(points)
    elif chart_type == "line":
        svg = _line_svg(points)
    else:
        svg = _bar_svg(points)
    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #172033; background: #f8fbff; }}
    .wrap {{ padding: 16px; }}
    h3 {{ margin: 0 0 4px; font-size: 18px; }}
    p {{ margin: 0 0 12px; color: #667085; font-size: 13px; }}
    svg {{ width: 100%; height: auto; display: block; }}
    .label {{ font-size: 11px; fill: #475467; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h3>{_escape_html(title)}</h3>
    <p>chart_type={_escape_html(chart_type)} · generated by TabRec V2 backend</p>
    {svg}
  </div>
</body>
</html>
"""


def _bar_svg(points: list[tuple[str, float]]) -> str:
    width, height = 720, 360
    left, top, bottom = 54, 28, 64
    max_value = max(value for _, value in points) or 1
    bar_gap = 8
    bar_width = (width - left - 24) / max(len(points), 1) - bar_gap
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-16}" y2="{height-bottom}" stroke="#c5cfdb"/>')
    for index, (label, value) in enumerate(points):
        x = left + index * (bar_width + bar_gap)
        bar_height = (height - top - bottom) * value / max_value
        y = height - bottom - bar_height
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="5" fill="#2563eb"/>')
        parts.append(f'<text class="label" x="{x + bar_width / 2:.1f}" y="{height-42}" text-anchor="middle">{_escape_html(label)}</text>')
        parts.append(f'<text class="label" x="{x + bar_width / 2:.1f}" y="{y-6:.1f}" text-anchor="middle">{value:g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _line_svg(points: list[tuple[str, float]]) -> str:
    width, height = 720, 360
    left, top, bottom = 54, 28, 64
    max_value = max(value for _, value in points) or 1
    span = max(len(points) - 1, 1)
    coords = []
    for index, (_, value) in enumerate(points):
        x = left + index * (width - left - 28) / span
        y = height - bottom - (height - top - bottom) * value / max_value
        coords.append((x, y))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    parts.append(f'<polyline points="{line}" fill="none" stroke="#2563eb" stroke-width="3"/>')
    for (x, y), (label, value) in zip(coords, points):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#2563eb"/>')
        parts.append(f'<text class="label" x="{x:.1f}" y="{height-42}" text-anchor="middle">{_escape_html(label)}</text>')
        parts.append(f'<text class="label" x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle">{value:g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _scatter_svg(points: list[tuple[str, float]]) -> str:
    width, height = 720, 360
    left, top, right, bottom = 60, 28, 24, 60
    values = [value for _, value in points]
    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum or 1
    step = (width - left - right) / max(len(points) - 1, 1)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    parts.append(
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" '
        f'y2="{height-bottom}" stroke="#c5cfdb"/>'
    )
    for index, (label, value) in enumerate(points):
        x = left + index * step
        y = top + (height - top - bottom) * (maximum - value) / span
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#2563eb" '
            f'stroke="#ffffff" stroke-width="2"/>'
        )
        parts.append(
            f'<text class="label" x="{x:.1f}" y="{height-38}" '
            f'text-anchor="middle">{_escape_html(label)}</text>'
        )
        parts.append(
            f'<text class="label" x="{x:.1f}" y="{y-10:.1f}" '
            f'text-anchor="middle">{value:g}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _pie_svg(points: list[tuple[str, float]], doughnut: bool = False) -> str:
    width, height = 720, 360
    cx, cy, radius = 190, 180, 120
    total = sum(max(value, 0) for _, value in points) or 1
    colors = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2", "#ea580c", "#4f46e5"]
    start = -math.pi / 2
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for index, (label, value) in enumerate(points):
        angle = max(value, 0) / total * math.tau
        end = start + angle
        large = 1 if angle > math.pi else 0
        x1, y1 = cx + radius * math.cos(start), cy + radius * math.sin(start)
        x2, y2 = cx + radius * math.cos(end), cy + radius * math.sin(end)
        color = colors[index % len(colors)]
        parts.append(
            f'<path d="M {cx} {cy} L {x1:.1f} {y1:.1f} A {radius} {radius} 0 {large} 1 {x2:.1f} {y2:.1f} Z" fill="{color}"/>'
        )
        legend_y = 42 + index * 24
        parts.append(f'<rect x="380" y="{legend_y-12}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text class="label" x="400" y="{legend_y}">{_escape_html(label)} · {value:g} · {value/total:.1%}</text>')
        start = end
    if doughnut:
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="58" fill="#f8fbff"/>')
    parts.append("</svg>")
    return "".join(parts)


def _radar_svg(points: list[tuple[str, float]]) -> str:
    width, height = 720, 360
    cx, cy, radius = 190, 180, 120
    max_value = max(value for _, value in points) or 1
    coords = []
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for index, (label, value) in enumerate(points):
        angle = -math.pi / 2 + index * math.tau / len(points)
        outer_x, outer_y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
        value_radius = radius * value / max_value
        x, y = cx + value_radius * math.cos(angle), cy + value_radius * math.sin(angle)
        coords.append((x, y))
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{outer_x:.1f}" y2="{outer_y:.1f}" stroke="#d0d7e2"/>')
        parts.append(f'<text class="label" x="{outer_x:.1f}" y="{outer_y:.1f}" text-anchor="middle">{_escape_html(label)}</text>')
    polygon = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    parts.append(f'<polygon points="{polygon}" fill="rgba(37,99,235,0.22)" stroke="#2563eb" stroke-width="3"/>')
    parts.append("</svg>")
    return "".join(parts)


def _as_float(value: Any) -> float | None:
    try:
        if value in ("", None):
            return None
        return float(str(value).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


def _escape_html(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#039;")
    )


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, list):
        return [_dump(item) for item in value]
    if isinstance(value, dict):
        return {key: _dump(item) for key, item in value.items()}
    return value


def _json_default(value: Any) -> Any:
    dumped = _dump(value)
    if dumped is value:
        return str(value)
    return dumped


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5002"))
    server = ThreadingHTTPServer((host, port), TabRecHandler)
    print(f"TabRec Agent backend running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
