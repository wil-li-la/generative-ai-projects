"""Tests for query expansion (parser + fallback paths only; no network)."""
from query_expansion import _parse_paraphrases, expand_query


def test_parse_valid_json_array():
    text = 'Here is the JSON: ["q1", "q2"]'
    assert _parse_paraphrases(text) == ["q1", "q2"]


def test_parse_strips_surrounding_whitespace():
    text = '["  q1  ", "\tq2\n"]'
    assert _parse_paraphrases(text) == ["q1", "q2"]


def test_parse_drops_non_string_items():
    text = '["valid", 42, null, "ok"]'
    assert _parse_paraphrases(text) == ["valid", "ok"]


def test_parse_malformed_returns_empty():
    assert _parse_paraphrases("not json at all") == []


def test_parse_non_list_returns_empty():
    assert _parse_paraphrases('{"foo": "bar"}') == []


def test_expand_query_empty_question_short_circuits():
    # Empty / whitespace-only questions must not trigger an LLM call.
    # Return shape is [original] with the original preserved.
    assert expand_query("") == [""]
    assert expand_query("   ") == ["   "]


def test_expand_query_unreachable_ollama_returns_original():
    # Point at a port where no server is listening; must fall back to [question].
    variants = expand_query(
        "What is the main contribution?",
        url="http://127.0.0.1:1/api/generate",
        timeout_seconds=1,
    )
    assert variants == ["What is the main contribution?"]
