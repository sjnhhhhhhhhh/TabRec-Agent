"""A mock index must never reach a paid model.

Every legacy node short-circuits on `index_name.startswith("mock")`, but the Pro
path has no such guard, and execute_agent defaults to Pro. A mock request was
therefore issuing real DashScope calls.
"""

from tabrec_agent.runtime import _resolve_react_engine
from tabrec_agent.schemas import InputPayload


def _payload(index_name: str, **overrides) -> InputPayload:
    return InputPayload(user_query="sum revenue", index_name=index_name, **overrides)


def test_mock_payload_is_pinned_to_the_deterministic_engine():
    engine = _resolve_react_engine(_payload("mock_excel_index"), thread_id="t")

    assert engine == "legacy"


def test_mock_wins_over_an_explicit_pro_request():
    # Honouring the request here would spend real money on a mock run.
    engine = _resolve_react_engine(
        _payload("mock_excel_index", react_engine="langchain"),
        thread_id="t",
        requested_engine="langchain",
    )

    assert engine == "legacy"


def test_a_real_index_still_honours_the_requested_engine():
    assert (
        _resolve_react_engine(
            _payload("excel_index"), thread_id="t", requested_engine="langchain"
        )
        == "langchain"
    )
    assert (
        _resolve_react_engine(
            _payload("excel_index"), thread_id="t", requested_engine="legacy"
        )
        == "legacy"
    )


def test_mock_run_spends_no_tokens():
    from backend import _execute_agent

    _state, performance = _execute_agent(_payload("mock_excel_index"))

    assert performance["llm"]["call_count"] == 0
    assert performance["llm"]["total_tokens"] == 0
