import json
from types import SimpleNamespace

from benchmark import pipeline_v1_worker
from benchmark.compare_report import build_comparison_report
from benchmark.mimo_adapter import DEFAULT_VALIDATION_SET, load_cases
from benchmark.run_compare import _one_per_category


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            }
        ).encode("utf-8")


def test_stratified_smoke_selects_one_case_per_category():
    selected = _one_per_category(load_cases(DEFAULT_VALIDATION_SET))

    assert len(selected) == 5
    assert {case.category for case in selected} == {
        "Lookup",
        "Calculate",
        "Compare",
        "Reasoning",
        "Visualize",
    }


def test_pipeline_v1_qwen_usage_is_captured(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr(pipeline_v1_worker, "urlopen", lambda *_args, **_kwargs: _FakeResponse())
    calls = []
    chat = pipeline_v1_worker._instrumented_chat(calls)
    client = SimpleNamespace(
        config=SimpleNamespace(
            dashscope_api_key="",
            dashscope_base_url="https://example.test/v1",
            api_max_retries=2,
            api_timeout_seconds=35,
        )
    )

    content = chat(
        client,
        [{"role": "system", "content": "You classify spreadsheet questions."}],
    )

    assert content == "ok"
    assert calls[0]["purpose"] == "router"
    assert calls[0]["model"] == "qwen-plus"
    assert calls[0]["total_tokens"] == 120


def test_comparison_report_keeps_backend_errors_in_accuracy_denominator(tmp_path):
    for backend, status, correct in (
        ("pipeline_v1", "error", False),
        ("langgraph_v2", "completed", True),
    ):
        prediction = {
            "validation_id": "lookup_1",
            "category": "Lookup",
            "language": "chinese",
            "gold_answer": "唐娜",
            "candidate_answer": "唐娜" if correct else "",
            "status": status,
            "backend": backend,
            "mode": "llm_plan",
            "performance": {
                "total_elapsed_ms": 100,
                "llm": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                    "call_count": 1,
                },
            },
        }
        score = {
            "validation_id": "lookup_1",
            "category": "Lookup",
            "status": "scored",
            "score": 1.0 if correct else 0.0,
            "strict_correct": correct,
            "label": "correct" if correct else "error",
        }
        (tmp_path / f"{backend}.jsonl").write_text(
            json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (tmp_path / f"{backend}.scored.jsonl").write_text(
            json.dumps(score, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    report = build_comparison_report(tmp_path)

    assert report["backends"]["pipeline_v1"]["text"]["strict_accuracy"] == 0.0
    assert report["backends"]["langgraph_v2"]["text"]["strict_accuracy"] == 1.0
    assert report["pairwise"]["langgraph_v2_only"] == 1
    assert (tmp_path / "benchmark_report.md").exists()
    assert (tmp_path / "comparison.per_case.csv").exists()
