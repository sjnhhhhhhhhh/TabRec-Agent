"""Metrics export and the ingestion job lifecycle it observes."""

import threading
import time

from tabrec_agent import prom_metrics
from tabrec_agent.knowledge_base import IngestionJob, KnowledgeBaseService


def _service(tmp_path) -> KnowledgeBaseService:
    return KnowledgeBaseService(root=tmp_path, index_builder=lambda _: {})


def test_wait_for_job_returns_as_soon_as_the_worker_finishes(tmp_path):
    """The old 20ms poll added up to a full tick of latency to a finished job."""
    service = _service(tmp_path)
    job = IngestionJob(job_id="j1", kind="reindex", filename=None, language=None)
    service._store_job(job)

    def finish():
        time.sleep(0.05)
        service._update_job("j1", status="succeeded", stage="complete")

    threading.Thread(target=finish, daemon=True).start()
    started = time.monotonic()
    result = service.wait_for_job("j1", timeout=5.0)
    elapsed = time.monotonic() - started

    assert result is not None and result["status"] == "succeeded"
    assert elapsed < 0.5, "wait_for_job did not wake on the completion signal"


def test_wait_for_job_still_honours_its_timeout(tmp_path):
    service = _service(tmp_path)
    service._store_job(
        IngestionJob(job_id="j2", kind="reindex", filename=None, language=None)
    )

    started = time.monotonic()
    result = service.wait_for_job("j2", timeout=0.15)

    assert 0.1 <= time.monotonic() - started < 2.0
    assert result is not None and result["status"] == "queued"


def test_wait_for_job_on_an_unknown_id_does_not_block(tmp_path):
    started = time.monotonic()
    assert _service(tmp_path).wait_for_job("nope", timeout=5.0) is None
    assert time.monotonic() - started < 0.5


def test_updating_a_job_evicted_by_the_cap_does_not_kill_the_worker(tmp_path):
    """_update_job indexed the dict directly, so an eviction raised KeyError."""
    service = _service(tmp_path)
    service._store_job(
        IngestionJob(job_id="old", kind="reindex", filename=None, language=None)
    )
    for index in range(25):
        service._store_job(
            IngestionJob(
                job_id=f"j{index}", kind="reindex", filename=None, language=None
            )
        )

    assert service.job("old") is None
    service._update_job("old", status="succeeded")  # must not raise


def test_an_evicted_job_releases_anyone_waiting_on_it(tmp_path):
    service = _service(tmp_path)
    service._store_job(
        IngestionJob(job_id="doomed", kind="reindex", filename=None, language=None)
    )
    for index in range(25):
        service._store_job(
            IngestionJob(
                job_id=f"k{index}", kind="reindex", filename=None, language=None
            )
        )

    started = time.monotonic()
    assert service.wait_for_job("doomed", timeout=5.0) is None
    assert time.monotonic() - started < 0.5


def test_job_status_counts_feeds_the_gauge(tmp_path):
    service = _service(tmp_path)
    service._store_job(
        IngestionJob(job_id="a", kind="reindex", filename=None, language=None)
    )
    service._store_job(
        IngestionJob(job_id="b", kind="reindex", filename=None, language=None)
    )
    service._update_job("b", status="failed")

    counts = service.job_status_counts()

    assert counts["queued"] == 1
    assert counts["failed"] == 1
    assert counts["running"] == 0


def test_exposition_is_scrapeable_and_carries_our_series():
    prom_metrics.record_llm(
        purpose="pro_stage_react",
        model="qwen-plus",
        elapsed_ms=4200,
        prompt_tokens=1000,
        completion_tokens=120,
        cached_tokens=456,
        attempts=2,
    )
    prom_metrics.publish_request(
        {
            "total_elapsed_ms": 31000,
            "nodes": [{"node": "run_pro_plan_stage", "phase": "execution", "elapsed_ms": 9000}],
        },
        engine="langchain",
        outcome="complete",
    )

    body, content_type = prom_metrics.render()
    text = body.decode("utf-8")

    assert "text/plain" in content_type
    if not prom_metrics.ENABLED:  # pragma: no cover - dependency absent
        return
    assert 'tabrec_llm_calls_total{model="qwen-plus",purpose="pro_stage_react"' in text
    assert 'tabrec_llm_retries_total{purpose="pro_stage_react"} 1.0' in text
    # The cache hit rate is exported as two counters, never as a precomputed ratio.
    assert 'kind="cached"' in text
    assert 'kind="prompt"' in text
    assert "tabrec_cache_hit_rate" not in text
    assert 'tabrec_requests_total{engine="langchain",outcome="complete"} 1.0' in text
    assert 'node="run_pro_plan_stage"' in text


def test_request_histogram_buckets_bracket_a_real_pro_run():
    """A 30–60s run must not land in +Inf, or histogram_quantile returns noise."""
    if not prom_metrics.ENABLED:  # pragma: no cover
        return
    assert max(b for b in prom_metrics._REQUEST_BUCKETS if b != float("inf")) >= 120
    assert max(b for b in prom_metrics._LLM_CALL_BUCKETS if b != float("inf")) >= 60


def test_llm_calls_outside_a_request_scope_are_still_exported():
    """Ingest-time header parsing has no RequestMetrics but is still paid traffic."""
    if not prom_metrics.ENABLED:  # pragma: no cover
        return
    from tabrec_agent.metrics import record_llm_call

    before = prom_metrics.LLM_CALLS.labels(
        purpose="header_parse", model="qwen-plus", success="true"
    )._value.get()
    record_llm_call(
        purpose="header_parse",
        provider="dashscope",
        model="qwen-plus",
        elapsed_ms=800,
        prompt_tokens=50,
    )
    after = prom_metrics.LLM_CALLS.labels(
        purpose="header_parse", model="qwen-plus", success="true"
    )._value.get()

    assert after == before + 1
