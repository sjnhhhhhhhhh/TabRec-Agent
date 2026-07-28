import json

from tabrec_agent.integrations import qwen_planner
from tabrec_agent.metrics import collect_request_metrics
from tabrec_agent.schemas import MainAgentConfig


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
                    "prompt_tokens": 120,
                    "completion_tokens": 18,
                    "total_tokens": 138,
                },
            }
        ).encode("utf-8")


def test_qwen_usage_is_recorded_in_request_metrics(monkeypatch):
    monkeypatch.setattr(qwen_planner, "urlopen", lambda *_args, **_kwargs: _FakeResponse())
    payload = {
        "model": "qwen-plus",
        "messages": [{"role": "user", "content": "test"}],
        "stream": False,
        "_metrics_purpose": "planner",
    }

    with collect_request_metrics() as metrics:
        content = qwen_planner._chat_completion(
            payload,
            "test-key",
            MainAgentConfig(planner_max_retries=0),
        )
        snapshot = metrics.snapshot(total_elapsed_ms=250)

    assert content == "ok"
    assert snapshot["total_elapsed_ms"] == 250
    assert snapshot["llm"]["call_count"] == 1
    assert snapshot["llm"]["prompt_tokens"] == 120
    assert snapshot["llm"]["completion_tokens"] == 18
    assert snapshot["llm"]["total_tokens"] == 138
    assert snapshot["llm"]["calls"][0]["purpose"] == "planner"
