from src.data.prompts import (
    build_messages,
    parse_label,
    parse_label_strict,
    PROMPTS,
    ID_TO_NAME,
    NAME_TO_ID,
    CLASS_DEFINITIONS,
)


def test_classes_loaded_from_classes_json():
    # 5 classes; ids 0..4
    assert set(ID_TO_NAME.keys()) == {0, 1, 2, 3, 4}
    assert ID_TO_NAME[0] == "Attribution Failure"
    assert ID_TO_NAME[4] == "Temporal"


def test_class_definitions_includes_all_five():
    for name in ID_TO_NAME.values():
        assert name in CLASS_DEFINITIONS


def test_build_messages_v1_basic_with_label():
    msgs = build_messages("v1_basic", review="R", evidence="E", label=2)
    assert msgs[0]["role"] == "system"
    assert "{class_definitions}" not in msgs[0]["content"]  # interpolated
    assert msgs[1]["role"] == "user"
    assert "R" in msgs[1]["content"]
    assert "E" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] == "Number"  # id 2


def test_build_messages_without_label_omits_assistant():
    msgs = build_messages("v1_basic", review="R", evidence="E", label=None)
    assert len(msgs) == 2
    assert msgs[-1]["role"] == "user"


def test_parse_label_exact_class_name():
    for idx, name in ID_TO_NAME.items():
        assert parse_label(name) == idx


def test_parse_label_case_insensitive():
    assert parse_label("ATTRIBUTION FAILURE") == 0
    assert parse_label("temporal") == 4


def test_parse_label_substring_match():
    assert parse_label("The answer is Entity.") == 1
    assert parse_label("Final Answer: Overgeneralization") == 3


def test_parse_label_falls_back_to_zero_on_no_match():
    assert parse_label("blah blah no class here") == 0


def test_parse_label_strict_returns_none_on_no_match():
    assert parse_label_strict("blah blah no class here") is None


def test_parse_label_strict_returns_id_on_match():
    assert parse_label_strict("Final Answer: Temporal") == 4
    assert parse_label_strict("entity") == 1


def test_parse_label_strict_prefers_final_answer_pattern():
    """When reasoning mentions multiple class names, the explicit Final Answer
    line should win — not the last raw substring."""
    out = (
        "The review mentions BERT (Entity) and 95% accuracy (Number). "
        "But the actual problem is the citation Smith et al. doesn't exist. "
        "Final Answer: Attribution Failure"
    )
    assert parse_label_strict(out) == 0  # Attribution Failure


def test_parse_label_strict_handles_multiple_final_answer_lines():
    """Should pick the LAST Final Answer line if the model produces several."""
    out = "Step 1, Final Answer: Entity. Wait, reconsidering... Final Answer: Number"
    assert parse_label_strict(out) == 2


def test_v6_grounded_completion_includes_evidence_quote():
    """Evidence-grounded template puts a quoted chunk into the assistant target.
    Reproducing it forces the model to attend to evidence at training time."""
    msgs = build_messages(
        "v6_grounded",
        review="some review",
        evidence="full evidence text...",
        label=1,  # Entity
        evidence_quote="The paper says GPT-2 with 12 transformer layers",
    )
    assert msgs[2]["role"] == "assistant"
    body = msgs[2]["content"]
    assert "The paper says GPT-2 with 12 transformer layers" in body
    assert "Final Answer: Entity" in body


def test_v6_grounded_works_without_quote_at_inference():
    """At inference (label=None), no assistant message at all → no need for
    evidence_quote (default empty string)."""
    msgs = build_messages("v6_grounded", review="r", evidence="e", label=None)
    assert len(msgs) == 2
    assert msgs[-1]["role"] == "user"


def test_parse_label_strict_tolerates_whitespace_and_case():
    assert parse_label_strict("FINAL ANSWER: ENTITY") == 1
    assert parse_label_strict("final\tanswer  :   Number") == 2
    assert parse_label_strict("final answer: attribution failure") == 0


def test_all_prompts_have_required_fields():
    for name, tpl in PROMPTS.items():
        assert "system" in tpl, name
        assert "user" in tpl, name
        assert "completion" in tpl, name
