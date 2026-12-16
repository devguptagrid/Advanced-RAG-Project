from unittest.mock import Mock

import pytest

from omnisearch.retrieval.query_transform import transform_query


def test_decomposition_keeps_original_and_accepts_fenced_json() -> None:
    question = "How does ToolJet authenticate users and store application data?"
    generate = Mock(return_value=(
        '```json\n["How does ToolJet authenticate users?", '
        '"Where does ToolJet store application data?"]\n```'
    ))

    queries = transform_query(question, generate, mode="decompose")

    assert queries == [
        question,
        "How does ToolJet authenticate users?",
        "Where does ToolJet store application data?",
    ]
    generate.assert_called_once()
    assert "subquestions" in generate.call_args.args[0]


def test_rewrite_accepts_a_single_quoted_query() -> None:
    question = "How do I get text from a scanned PDF?"
    generate = Mock(return_value='"scanned PDF optical character recognition"')

    assert transform_query(question, generate, mode="rewrite") == [
        question,
        "scanned PDF optical character recognition",
    ]


def test_expansion_limits_distinct_variants_and_skips_invalid_items() -> None:
    question = "ToolJet frontend architecture"
    generate = Mock(return_value=(
        '["tooljet  FRONTEND architecture", null, "", "ToolJet client modules", '
        '"tooljet client modules", "ToolJet web application structure", "extra query"]'
    ))

    assert transform_query(question, generate, mode="expand", max_variants=2) == [
        question,
        "ToolJet client modules",
        "ToolJet web application structure",
    ]


@pytest.mark.parametrize("response", ["No JSON here", '{"query": "OCR"}', "[]"])
def test_unusable_model_response_falls_back_to_original(response: str) -> None:
    assert transform_query("How does OCR work?", lambda _: response, mode="expand") == [
        "How does OCR work?"
    ]
