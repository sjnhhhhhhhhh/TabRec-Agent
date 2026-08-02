from tabrec_agent.nodes.answer_agent import _normalize_markdown_answer


def test_normalize_markdown_answer_converts_escaped_newlines():
    answer = "2座：**京基金融大厦**\\n（深圳）、**赛格广场**\\n（深圳）"

    normalized = _normalize_markdown_answer(answer)

    assert "\\n" not in normalized
    assert normalized.splitlines() == [
        "2座：**京基金融大厦**",
        "（深圳）、**赛格广场**",
        "（深圳）",
    ]
