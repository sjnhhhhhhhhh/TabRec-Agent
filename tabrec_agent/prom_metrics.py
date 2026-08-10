"""Process-level Prometheus export for the per-request metrics we already collect.

``metrics.RequestMetrics`` is per-request: it is built, filled, snapshotted onto
the response, and dropped. Prometheus needs the opposite lifetime — cumulative
series that live as long as the process and are scraped. This module is only that
adapter; every instrumentation point already existed.

Two deliberate choices worth knowing before adding to this file.

**Ratios are never exported.** ``snapshot()`` computes ``cache_hit_rate``, but a
precomputed ratio cannot be aggregated correctly across time or instances. We
export the numerator and denominator as counters and let PromQL divide.

**LLM calls are recorded at their source, not from the snapshot.** Recording them
while fanning out a request snapshot would silently drop every call made outside
a request scope — index building and header parsing at ingest time — because those
have no ``RequestMetrics`` in context. So ``metrics.record_llm_call`` reports here
unconditionally, and this module's request-level publish deliberately does not
touch the LLM counters.

The dependency is optional: without ``prometheus_client`` installed, every
function here becomes a no-op and the rest of the system is unaffected.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

try:  # pragma: no cover - exercised by whichever branch the environment has
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram
    from prometheus_client import generate_latest as _generate_latest

    ENABLED = True
except ImportError:  # pragma: no cover
    ENABLED = False
    CONTENT_TYPE_LATEST = "text/plain; charset=utf-8"


# A Pro request is tens of seconds, so prometheus_client's default buckets — which
# top out at 10s — would drop nearly every observation into +Inf and make
# histogram_quantile return noise. These brackets are chosen to straddle the real
# distributions measured on the MiMoTable benchmark.
_LLM_CALL_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 45, 60, 120, float("inf"))
_NODE_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, float("inf"))
_REQUEST_BUCKETS = (1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300, float("inf"))

# Label values must come from bounded sets. purpose, node, phase, model and engine
# all are. Never add thread_id, session_id, table_id, workbook or query text: each
# would multiply the series count by the number of distinct requests.
if ENABLED:
    LLM_CALLS = Counter(
        "tabrec_llm_calls_total",
        "Model calls issued, by call site and outcome.",
        ["purpose", "model", "success"],
    )
    LLM_CALL_DURATION = Histogram(
        "tabrec_llm_call_duration_seconds",
        "Wall-clock duration of one model call.",
        ["purpose", "model"],
        buckets=_LLM_CALL_BUCKETS,
    )
    LLM_TOKENS = Counter(
        "tabrec_llm_tokens_total",
        "Tokens billed, by kind. cached/prompt gives the context cache hit rate.",
        ["purpose", "model", "kind"],
    )
    LLM_RETRIES = Counter(
        "tabrec_llm_retries_total",
        "Retried model calls, excluding the first attempt.",
        ["purpose"],
    )
    NODE_DURATION = Histogram(
        "tabrec_node_duration_seconds",
        "Wall-clock duration of one graph node.",
        ["node", "phase"],
        buckets=_NODE_BUCKETS,
    )
    REQUESTS = Counter(
        "tabrec_requests_total",
        "Finished agent runs, by engine and terminal outcome.",
        ["engine", "outcome"],
    )
    REQUEST_DURATION = Histogram(
        "tabrec_request_duration_seconds",
        "End-to-end duration of one agent run.",
        ["engine"],
        buckets=_REQUEST_BUCKETS,
    )
    REQUESTS_IN_FLIGHT = Gauge(
        "tabrec_requests_in_flight",
        "Agent runs currently executing.",
    )
    CHECKPOINTS_RESIDENT = Gauge(
        "tabrec_checkpoints_resident",
        "Threads held in the in-memory checkpointer. Should plateau, not climb.",
    )
    RETRIEVER_SLOTS_IN_USE = Gauge(
        "tabrec_retriever_slots_in_use",
        "Occupied cloud-retriever slots. At the ceiling, requests shed to lexical.",
    )
    INGESTION_JOBS = Gauge(
        "tabrec_ingestion_jobs",
        "Ingestion jobs tracked, by status.",
        ["status"],
    )
    INGESTION_REJECTED = Counter(
        "tabrec_ingestion_rejected_total",
        "Ingestion submissions refused because the queue was full.",
        ["reason"],
    )


def record_llm(
    *,
    purpose: str,
    model: str,
    elapsed_ms: int,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    attempts: int = 1,
    success: bool = True,
    **_ignored: Any,
) -> None:
    """Called from ``metrics.record_llm_call`` for every call, in or out of a request."""

    if not ENABLED:
        return
    model = model or "unknown"
    LLM_CALLS.labels(purpose=purpose, model=model, success=str(success).lower()).inc()
    LLM_CALL_DURATION.labels(purpose=purpose, model=model).observe(elapsed_ms / 1000)
    for kind, value in (
        ("prompt", prompt_tokens),
        ("completion", completion_tokens),
        ("cached", cached_tokens),
    ):
        if value:
            LLM_TOKENS.labels(purpose=purpose, model=model, kind=kind).inc(value)
    if attempts > 1:
        LLM_RETRIES.labels(purpose=purpose).inc(attempts - 1)


def publish_request(
    snapshot: dict[str, Any],
    *,
    engine: str,
    outcome: str,
) -> None:
    """Fan a finished run's node and request-level timings out to the registry.

    Intentionally ignores ``snapshot["llm"]`` — see the module docstring.
    """

    if not ENABLED:
        return
    REQUESTS.labels(engine=engine, outcome=outcome).inc()
    REQUEST_DURATION.labels(engine=engine).observe(
        int(snapshot.get("total_elapsed_ms", 0)) / 1000
    )
    for node in snapshot.get("nodes") or []:
        NODE_DURATION.labels(
            node=str(node.get("node", "unknown")),
            phase=str(node.get("phase", "execution")),
        ).observe(int(node.get("elapsed_ms", 0)) / 1000)


@contextmanager
def track_in_flight() -> Iterator[None]:
    if not ENABLED:
        yield
        return
    REQUESTS_IN_FLIGHT.inc()
    try:
        yield
    finally:
        REQUESTS_IN_FLIGHT.dec()


def set_checkpoints_resident(count: int) -> None:
    if ENABLED:
        CHECKPOINTS_RESIDENT.set(count)


def set_retriever_slots_in_use(count: int) -> None:
    if ENABLED:
        RETRIEVER_SLOTS_IN_USE.set(count)


def set_ingestion_jobs(counts: dict[str, int]) -> None:
    if ENABLED:
        for status, count in counts.items():
            INGESTION_JOBS.labels(status=status).set(count)


def record_ingestion_rejected(reason: str) -> None:
    if ENABLED:
        INGESTION_REJECTED.labels(reason=reason).inc()


def render() -> tuple[bytes, str]:
    """Exposition payload for GET /metrics."""

    if not ENABLED:
        return (
            b"# prometheus_client is not installed; no metrics are exported\n",
            CONTENT_TYPE_LATEST,
        )
    return _generate_latest(), CONTENT_TYPE_LATEST
