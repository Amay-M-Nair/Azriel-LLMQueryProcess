"""Classification and routing, including the table from the project plan.

Nothing here reaches the network: the model is stood in for by fakes, so the
tests state exactly what a good reply, a bad reply and an outage each do.
"""

import pytest

from backend import router
from backend.intent_classifier import (
    CALCULATION,
    DOCUMENT_QUERY,
    GENERAL,
    SUMMARIZATION,
    UNKNOWN,
    classify,
    classify_by_rule,
)
from backend.llm import ProviderError, ProviderNotReady
from backend.providers.base import Provider

SOURCES = ["employee_handbook.pdf"]


class FakeProvider(Provider):
    """Replies with whatever it was given, and counts how often it was asked."""

    name = "fake"

    def __init__(self, reply="", raises=None):
        self.reply, self.raises, self.calls = reply, raises, 0

    def stream(self, system, prompt):
        self.calls += 1
        if self.raises:
            raise self.raises
        yield self.reply

    def check_ready(self):
        return None


def json_reply(intent, retrieval):
    return '{"intent": "%s", "requires_retrieval": %s}' % (
        intent, "true" if retrieval else "false"
    )


# --- The project plan's intent table (doc section 7) -----------------------

@pytest.mark.parametrize(
    "query, expected_intent, expects_retrieval, expected_route",
    [
        ("Explain transformers", GENERAL, False, router.DIRECT),
        ("What is 25% of 800?", CALCULATION, False, router.CALCULATE),
        ("What is our leave policy?", DOCUMENT_QUERY, True, router.RETRIEVAL),
        ("Summarize this PDF", SUMMARIZATION, True, router.RETRIEVAL),
    ],
)
def test_plan_intent_table(query, expected_intent, expects_retrieval, expected_route):
    provider = FakeProvider(json_reply(expected_intent, expects_retrieval))
    intent = classify(query, has_index=True, sources=SOURCES, provider=provider)
    assert intent.name == expected_intent
    assert intent.requires_retrieval is expects_retrieval
    assert router.route(intent, has_index=True).name == expected_route


# --- Heuristics settle the easy ones without paying for a call ------------

@pytest.mark.parametrize(
    "query, expected",
    [
        ("what is 25% of 800?", CALCULATION),
        ("2 + 2", CALCULATION),
        ("summarize this document", SUMMARIZATION),
        ("Summarise the PDF", SUMMARIZATION),
        ("tl;dr", SUMMARIZATION),
        ("give me an overview", SUMMARIZATION),
        ("what is this document about?", SUMMARIZATION),
        ("", UNKNOWN),
        ("   ", UNKNOWN),
    ],
)
def test_rules_decide_without_the_model(query, expected):
    provider = FakeProvider(json_reply(GENERAL, False))
    intent = classify(query, has_index=True, sources=SOURCES, provider=provider)
    assert intent.name == expected
    assert intent.method == "heuristic"
    assert provider.calls == 0, "a rule should have settled this for free"


def test_ambiguous_query_does_reach_the_model():
    provider = FakeProvider(json_reply(DOCUMENT_QUERY, True))
    intent = classify("what is the refund window?", has_index=True,
                      sources=SOURCES, provider=provider)
    assert provider.calls == 1
    assert intent.method == "llm"


def test_no_index_means_no_call_and_no_retrieval():
    """With nothing indexed there is nothing to decide - the model can't help."""
    provider = FakeProvider(json_reply(DOCUMENT_QUERY, True))
    intent = classify("what is our refund policy?", has_index=False, provider=provider)
    assert provider.calls == 0
    assert intent.name == GENERAL
    assert intent.requires_retrieval is False


def test_summary_request_with_nothing_indexed_is_unknown():
    intent = classify_by_rule("summarize this document", has_index=False)
    assert intent.name == UNKNOWN
    assert router.route(intent, has_index=False).name == router.CLARIFY


# --- Structured replies (ROADMAP 3.3): validated, asked again once, then a fallback ---

class SequenceProvider(Provider):
    """Replies with each of its replies in turn, and keeps every prompt."""

    name = "fake"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def stream(self, system, prompt):
        self.prompts.append(prompt)
        yield self.replies.pop(0)

    def check_ready(self):
        return None


@pytest.mark.roadmap("3.3")
@pytest.mark.parametrize("reply", [
    "I think this is a document query.",
    '```json\n{"intent": "general", "requires_retrieval": false}\n```',
    '{"intent": "banana", "requires_retrieval": true}',
    '{"intent": "document_query", "requires_retrieval": "yes"}',
    '{"intent": "general"}',
])
def test_an_invalid_reply_is_shown_to_the_model_and_asked_again(reply):
    provider = SequenceProvider(reply, json_reply(GENERAL, False))
    seen = []
    metered = provider.metered(lambda usage: None, seen.append)
    intent = classify("what is the refund window?", has_index=True, sources=SOURCES, provider=metered)
    assert (intent.name, intent.method) == (GENERAL, "llm")
    assert len(provider.prompts) == 2
    assert reply[:30] in provider.prompts[1], "the model is shown its own reply"
    assert "not accepted" in provider.prompts[1]
    assert seen and seen[0]["schema"] == "IntentResult" and seen[0]["retried"] is True


@pytest.mark.roadmap("3.3")
def test_invalid_twice_falls_back_and_says_so():
    """Grounded and cited is the recoverable mistake; answering from memory is not."""
    provider = SequenceProvider("no idea, sorry", "still no idea")
    seen = []
    intent = classify("what is the refund window?", has_index=True, sources=SOURCES,
                      provider=provider.metered(lambda usage: None, seen.append))
    assert intent.name == DOCUMENT_QUERY and intent.method == "fallback"
    assert "did not validate" in intent.reason
    assert "call failed" not in intent.reason, "the evaluation remakes failed calls; an invalid reply is counted"
    assert [e["retried"] for e in seen] == [True, False]
    assert router.route(intent, has_index=True).name == router.RETRIEVAL


@pytest.mark.roadmap("3.3")
def test_the_classifier_no_longer_parses_by_hand():
    from backend import intent_classifier

    assert not hasattr(intent_classifier, "parse_reply"), "3.3 replaces parse_reply"


@pytest.mark.parametrize("failure", [ProviderNotReady("no key"),
                                     ProviderError("503"),
                                     RuntimeError("socket closed")])
def test_provider_failure_never_sinks_the_question(failure):
    provider = FakeProvider(raises=failure)
    intent = classify("what is the refund window?", has_index=True,
                      sources=SOURCES, provider=provider)
    assert intent.method == "fallback"
    assert intent.name == DOCUMENT_QUERY


def test_no_provider_at_all_still_routes():
    intent = classify("what is the refund window?", has_index=True, provider=None)
    assert intent.method == "fallback"
    assert intent.name == DOCUMENT_QUERY


# --- The router's own guard -----------------------------------------------

def test_retrieval_is_downgraded_when_the_index_vanished():
    """A model can ask for documents that are no longer there."""
    provider = FakeProvider(json_reply(DOCUMENT_QUERY, True))
    intent = classify("what is the refund window?", has_index=True,
                      sources=SOURCES, provider=provider)
    decision = router.route(intent, has_index=False)
    assert decision.name == router.DIRECT
    assert decision.downgraded_from == DOCUMENT_QUERY


def test_model_asking_for_retrieval_without_an_index_is_corrected():
    provider = FakeProvider(json_reply(DOCUMENT_QUERY, True))
    intent = classify("anything at all here", has_index=False, provider=provider)
    assert intent.requires_retrieval is False


def test_route_flags_describe_the_path():
    provider = FakeProvider(json_reply(DOCUMENT_QUERY, True))
    retrieval = router.route(
        classify("refund window?", has_index=True, sources=SOURCES, provider=provider),
        has_index=True,
    )
    assert retrieval.cites_sources and retrieval.uses_model

    calculation = router.route(classify_by_rule("2+2", has_index=True), has_index=True)
    assert not calculation.uses_model, "arithmetic must not cost an API call"
    assert not calculation.cites_sources


# --- The SEC classifier (NEO, 2026-11-29) ------------------------------------

SEC_SOURCES = ["AAPL 10-K FY2026", "AAPL 10-Q Q12026", "JNJ 10-K FY2025", "WMT 10-K FY2026", "JPM 10-K FY2025"]


class RecordingProvider(FakeProvider):
    """Also keeps the prompt it was sent."""

    def stream(self, system, prompt):
        self.system, self.prompt = system, prompt
        yield from super().stream(system, prompt)


@pytest.mark.parametrize("query, ticker", [
    ("What were Apple's total net sales in fiscal 2026?", "AAPL"),
    ("JPM CET1 ratio at year end", "JPM"),
    ("How did Johnson & Johnson's oncology sales grow?", "JNJ"),
    ("What did J&J say about talc?", "JNJ"),
    ("How many associates does walmart employ?", "WMT"),
])
def test_naming_a_tracked_company_is_a_filing_question_for_free(query, ticker):
    provider = FakeProvider(json_reply(UNKNOWN, False))
    intent = classify(query, has_index=True, sources=SEC_SOURCES, provider=provider)
    assert (intent.name, intent.method) == (DOCUMENT_QUERY, "heuristic")
    assert ticker in intent.reason
    assert provider.calls == 0


@pytest.mark.parametrize("query", [
    "What do pineapple prices do in winter?",     # "apple" inside another word
    "What were Microsoft's net sales?",           # tracked, but no filings indexed for it
    "aapl revenue",                               # a ticker only counts in capitals
])
def test_a_company_name_must_be_a_whole_name_with_filings_indexed(query):
    assert classify_by_rule(query, True, SEC_SOURCES, []) is None


def test_a_follow_up_in_a_conversation_is_a_filing_question_for_free():
    provider = FakeProvider(json_reply(UNKNOWN, False))
    history = [{"question": "What were JPMorgan's noninterest expenses in 2025?", "answer": "$91 billion."}]
    intent = classify("Why did it go up?", has_index=True, sources=SEC_SOURCES, provider=provider, history=history)
    assert (intent.name, intent.method) == (DOCUMENT_QUERY, "heuristic")
    assert provider.calls == 0
    alone = classify("Why did it go up?", has_index=True, sources=SEC_SOURCES, provider=provider)
    assert alone.method == "llm", "without a conversation it is not a follow-up"


def test_the_model_sees_the_earlier_questions_and_a_short_list_of_companies():
    provider = RecordingProvider(json_reply(DOCUMENT_QUERY, True))
    history = [{"question": "How did the segment do?", "answer": "Well."}]
    classify("How much did STELARA sales fall from fiscal 2024 to fiscal 2025?", has_index=True,
             sources=SEC_SOURCES, provider=provider, history=history)
    assert "Earlier question: How did the segment do?" in provider.prompt
    assert "Well." not in provider.prompt, "answers cost tokens and do not help classify"
    assert "AAPL, JNJ, WMT, JPM (10-K and 10-Q, fiscal 2025-2026)" in provider.prompt
    assert "SEC filings" in provider.system and "uploaded" not in provider.system


def test_an_unknown_from_the_model_still_searches_when_filings_are_indexed():
    provider = FakeProvider(json_reply(UNKNOWN, False))
    intent = classify("How many clubs does it operate?", has_index=True, sources=SEC_SOURCES, provider=provider)
    assert intent.name == DOCUMENT_QUERY and intent.requires_retrieval
    assert "searched anyway" in intent.reason
    assert router.route(intent, has_index=True).name == router.RETRIEVAL


def test_only_an_empty_question_is_sent_to_clarify():
    intent = classify("   ", has_index=True, sources=SEC_SOURCES, provider=FakeProvider(json_reply(UNKNOWN, False)))
    assert router.route(intent, has_index=True).name == router.CLARIFY


def test_unparseable_source_names_are_listed_as_they_are():
    from utils import prompts

    assert prompts.describe_sources(["handbook.pdf"]) == "handbook.pdf"
    assert prompts.describe_sources([]) == "(none)"


def test_every_stage_runs_at_temperature_zero():
    """Labelling stages since the SEC classifier; the answer and the facets since
    the owner's choice after 3.3 (NEO, D8)."""
    from backend.providers.groq_provider import GroqProvider
    from utils import config

    provider = GroqProvider(api_key="test")
    assert provider.for_stage("classify").temperature == 0.0
    assert provider.for_stage("rewrite").temperature == 0.0
    assert provider.for_stage("facets").temperature == 0.0
    assert provider.for_stage("answer").temperature == 0.0
    assert config.GROQ_TEMPERATURE == 1.0, "the default stays for 6.2 to measure against"
