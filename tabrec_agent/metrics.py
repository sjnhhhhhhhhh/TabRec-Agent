from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator


PHASE_NAMES = ("retrieval", "planning", "execution", "synthesis")


@dataclass
class RequestMetrics:
    started_at: float = field(default_factory=time.monotonic)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    node_calls: list[dict[str, Any]] = field(default_factory=list)

    def record_llm(
        self,
        *,
        purpose: str,
        provider: str,
        model: str,
        elapsed_ms: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cached_tokens: int = 0,
        attempts: int = 1,
        success: bool = True,
    ) -> None:
        self.llm_calls.append(
            {
                "purpose": purpose,
                "provider": provider,
                "model": model,
                "elapsed_ms": max(0, elapsed_ms),
                "prompt_tokens": max(0, prompt_tokens),
                "completion_tokens": max(0, completion_tokens),
                "total_tokens": max(
                    0,
                    total_tokens or prompt_tokens + completion_tokens,
                ),
                # DashScope's implicit context cache bills these at a discount.
                # Counting them at full price overstates a run's real cost.
                "cached_tokens": max(0, cached_tokens),
                "attempts": max(1, attempts),
                "success": success,
            }
        )

    def record_node(self, node: str, phase: str, elapsed_ms: int) -> None:
        self.node_calls.append(
            {
                "node": node,
                "phase": phase if phase in PHASE_NAMES else "execution",
                "elapsed_ms": max(0, elapsed_ms),
            }
        )

    def snapshot(self, total_elapsed_ms: int | None = None) -> dict[str, Any]:
        phase_elapsed_ms = {phase: 0 for phase in PHASE_NAMES}
        for call in self.node_calls:
            phase_elapsed_ms[call["phase"]] += call["elapsed_ms"]

        prompt_tokens = sum(call["prompt_tokens"] for call in self.llm_calls)
        completion_tokens = sum(call["completion_tokens"] for call in self.llm_calls)
        total_tokens = sum(call["total_tokens"] for call in self.llm_calls)
        cached_tokens = sum(call.get("cached_tokens", 0) for call in self.llm_calls)
        elapsed_ms = (
            max(0, total_elapsed_ms)
            if total_elapsed_ms is not None
            else int((time.monotonic() - self.started_at) * 1000)
        )

        return {
            "total_elapsed_ms": elapsed_ms,
            "phase_elapsed_ms": phase_elapsed_ms,
            "nodes": list(self.node_calls),
            "llm": {
                "call_count": len(self.llm_calls),
                "successful_calls": sum(
                    1 for call in self.llm_calls if call["success"]
                ),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cached_tokens": cached_tokens,
                "cache_hit_rate": (
                    round(cached_tokens / prompt_tokens, 4) if prompt_tokens else 0.0
                ),
                "calls": list(self.llm_calls),
            },
            "token_scope": (
                "DashScope generation calls only; retrieval embedding and reranker "
                "usage are excluded."
            ),
        }


_CURRENT_METRICS: ContextVar[RequestMetrics | None] = ContextVar(
    "tabrec_request_metrics",
    default=None,
)


class LLMBudgetExceeded(RuntimeError):
    """Raised before an API request would exceed a run's call budget."""


def ensure_llm_call_budget(max_calls: int | None) -> None:
    if max_calls is None:
        return
    collector = _CURRENT_METRICS.get()
    if collector is not None and len(collector.llm_calls) >= max_calls:
        raise LLMBudgetExceeded(
            f"LLM call budget exhausted ({max_calls} calls per run)"
        )


@contextmanager
def collect_request_metrics() -> Iterator[RequestMetrics]:
    collector = RequestMetrics()
    token = _CURRENT_METRICS.set(collector)
    try:
        yield collector
    finally:
        _CURRENT_METRICS.reset(token)


def record_llm_call(**kwargs: Any) -> None:
    collector = _CURRENT_METRICS.get()
    if collector is not None:
        collector.record_llm(**kwargs)
    # Outside the None check on purpose. Calls made with no request in context —
    # index building, header parsing at ingest time — have no per-request
    # collector but are exactly the paid traffic that must stay visible in
    # monitoring. Imported here to keep the optional dependency off this module's
    # import path.
    from tabrec_agent import prom_metrics

    prom_metrics.record_llm(**kwargs)
