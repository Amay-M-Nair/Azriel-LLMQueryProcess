"""The model replies' schemas (ROADMAP 3.1).

Each schema has to do three things: accept a good reply, refuse a bad one with
a message worth showing the model (3.3 feeds it back), and describe itself in
the JSON Schema subset Groq's strict mode accepts (3.2 sends it).
"""

import json

import pytest
from pydantic import TypeAdapter, ValidationError

import schemas
from backend import intent_classifier
from schemas import Answer, Claim, IntentResult, RewriteResult

pytestmark = pytest.mark.roadmap("3.1")


def answer_json(claims, declined=False, reason=None) -> str:
    return json.dumps({"claims": claims, "declined": declined, "decline_reason": reason})


def errors_of(call) -> str:
    with pytest.raises(ValidationError) as caught:
        call()
    return str(caught.value)


# --- Strict-mode JSON Schema ----------------------------------------------------

def every_object(node):
    """Every object schema inside `node`, however deeply nested."""
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from every_object(value)
    elif isinstance(node, list):
        for value in node:
            yield from every_object(value)


@pytest.mark.parametrize("reply", schemas.REPLIES, ids=lambda r: r.__name__)
def test_schema_fits_groq_strict_mode(reply):
    schema = reply.response_schema()
    objects = list(every_object(schema))
    assert objects, "no object in the schema"
    for node in objects:
        assert node["additionalProperties"] is False, "strict mode needs closed objects"
        assert set(node["required"]) == set(node["properties"]), "strict mode needs every property required"
    text = json.dumps(schema)
    for keyword in ('"default"', '"title"', '"minLength"', '"maxLength"', '"pattern"',
                    '"minimum"', '"maximum"', '"minItems"', '"maxItems"', '"format"'):
        assert keyword not in text, f"{keyword} is outside strict mode's documented subset"
    # Groq: a-z, A-Z, 0-9, _ and -, at most 64 characters.
    assert len(reply.schema_name()) <= 64
    assert all(c.isalnum() or c in "_-" for c in reply.schema_name())


def test_an_optional_value_is_required_but_nullable():
    prop = Answer.response_schema()["properties"]["decline_reason"]
    assert {"type": "null"} in prop["anyOf"]
    assert "decline_reason" in Answer.response_schema()["required"]


def test_a_field_named_like_a_keyword_survives_the_cleanup():
    raw = {"type": "object", "properties": {"title": {"type": "string", "title": "Title"},
                                            "default": {"type": "integer"}}}
    cleaned = schemas._strict(raw)
    assert set(cleaned["properties"]) == {"title", "default"}
    assert cleaned["properties"]["title"] == {"type": "string"}
    assert cleaned["required"] == ["title", "default"]


def test_schema_names():
    assert [r.schema_name() for r in schemas.REPLIES] == ["intent_result", "rewrite_result", "query_facets", "search_queries",
                                                       "hypothetical_passage", "answer", "decomposition",
                                                       "step_figures", "sorted_excerpts"]


# --- IntentResult ---------------------------------------------------------------

def test_intents_match_the_classifier():
    assert set(IntentResult.response_schema()["properties"]["intent"]["enum"]) == set(intent_classifier.INTENTS)


def test_intent_accepts_a_good_reply():
    got = IntentResult.parse('{"intent": "document_query", "requires_retrieval": true}')
    assert (got.intent, got.requires_retrieval) == ("document_query", True)


@pytest.mark.parametrize("raw", [
    '{"intent": "weather", "requires_retrieval": false}',            # not an intent
    '{"intent": "general"}',                                           # flag missing
    '{"intent": "general", "requires_retrieval": false, "why": "x"}',  # an extra field
    '{"intent": "general", "requires_retrieval": "no"}',               # not a boolean
    'Here you go: {"intent": "general", "requires_retrieval": false}',  # not JSON
])
def test_intent_refuses_a_bad_reply(raw):
    with pytest.raises(ValidationError):
        IntentResult.parse(raw)


# --- RewriteResult --------------------------------------------------------------

def test_rewrite_strips_and_accepts():
    got = RewriteResult.parse('{"question": "  How did Apple\'s services revenue change in fiscal 2026?  "}')
    assert got.question == "How did Apple's services revenue change in fiscal 2026?"


@pytest.mark.parametrize("question, says", [
    ("   ", "empty"),
    ("What about Q3?\nI resolved 'it' to Apple.", "single line"),
    ("x" * (schemas.MAX_REWRITE_CHARS + 1), "longer than"),
])
def test_rewrite_refuses_what_is_not_one_question(question, says):
    assert says in errors_of(lambda: RewriteResult.parse(json.dumps({"question": question})))


# --- Answer ---------------------------------------------------------------------

def test_answer_with_claims():
    raw = answer_json([
        {"text": "Total net sales were $416,161 million in fiscal 2026.", "citations": [2, 1, 2]},
        {"text": "Services grew 14%.", "citations": [3]},
    ])
    got = Answer.parse(raw, sources=5)
    assert got.claims[0].citations == [1, 2], "repeats and order are normalised"
    assert got.cited == [1, 2, 3]
    assert not got.declined and got.decline_reason is None
    assert got.text() == ("Total net sales were $416,161 million in fiscal 2026. [1, 2] "
                          "Services grew 14%. [3]")


def test_a_partial_answer_names_its_gap():
    raw = answer_json([{"text": "Q3 revenue was $94.9 billion.", "citations": [1]}],
                      reason="The excerpts do not give the fourth quarter.")
    got = Answer.parse(raw, sources=2)
    assert got.text().endswith("[1] The excerpts do not give the fourth quarter.")


def test_a_decline():
    got = Answer.parse(answer_json([], declined=True, reason="The filings do not give a headcount for 2023."),
                       sources=5)
    assert got.declined and got.claims == []
    assert got.text() == "The filings do not give a headcount for 2023."


def test_an_empty_reason_is_no_reason():
    got = Answer.parse(answer_json([{"text": "x", "citations": [1]}], reason="  "), sources=1)
    assert got.decline_reason is None


@pytest.mark.parametrize("raw, says", [
    (answer_json([], declined=True), "must say what the excerpts do not cover"),
    (answer_json([], declined=True, reason="   "), "must say what the excerpts do not cover"),
    (answer_json([{"text": "x", "citations": [1]}], declined=True, reason="r"), "has no claims"),
    (answer_json([]), "needs at least one claim"),
    (answer_json([{"text": "", "citations": [1]}]), "must say something"),
    (answer_json([{"text": "x", "citations": [0]}]), "start at 1"),
    (answer_json([{"text": "x", "citations": ["2"]}]), "valid integer"),
    (answer_json([{"text": "x", "citations": [1]}], declined="false"), "valid boolean"),
    (answer_json([{"text": "x"}]), "Field required"),
    (answer_json([{"text": "x", "citations": [1], "page": 3}]), "Extra inputs"),
])
def test_answer_refuses_a_bad_reply(raw, says):
    assert says in errors_of(lambda: Answer.parse(raw))


def test_citations_are_held_to_this_questions_excerpts():
    uncited = answer_json([{"text": "x", "citations": []}])
    assert "at least one excerpt" in errors_of(lambda: Answer.parse(uncited, sources=5))
    beyond = answer_json([{"text": "x", "citations": [6]}])
    assert "only 5 excerpts" in errors_of(lambda: Answer.parse(beyond, sources=5))
    # A direct answer has nothing to cite, and must not pretend to.
    assert Answer.parse(uncited, sources=0).text() == "x"
    assert "no excerpts to cite" in errors_of(lambda: Answer.parse(answer_json([{"text": "x", "citations": [1]}]),
                                                                    sources=0))
    # Without the context only positivity is checked.
    assert Answer.parse(beyond).cited == [6]


# --- The API's models -----------------------------------------------------------

@pytest.mark.parametrize("value", [
    IntentResult(intent="general", requires_retrieval=False),
    RewriteResult(question="What were Apple's net sales in fiscal 2026?"),
    Answer(claims=[Claim(text="Net sales rose.", citations=[1])], declined=False),
    Answer(claims=[], declined=True, decline_reason="Not covered."),
], ids=lambda v: type(v).__name__)
def test_round_trips_as_json(value):
    """What the API sends (an event's JSON) reads back as the same object."""
    sent = value.model_dump_json()
    assert type(value).model_validate_json(sent) == value
    assert TypeAdapter(type(value)).validate_python(json.loads(sent)) == value
