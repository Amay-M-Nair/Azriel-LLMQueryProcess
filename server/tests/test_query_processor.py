"""The orchestrator and the rewriter, with the model stood in for by fakes."""

import json

import numpy as np
import pytest

from backend import router
from backend.query_processor import answer_now, process
from backend.query_rewriter import needs_rewriting, rewrite
from backend.providers.base import Provider
from backend.query_processor import UNREADABLE
from utils import config
from ingestion.chunker import Chunk

INTENT = '{"intent":"document_query","requires_retrieval":true}'
FACETS = '{"periods":[],"metric":null}'  # the facets step (NEO, after 3.3)


def answer_reply(text, *citations):
    """A structured answer of one claim, as a model in strict mode would send it."""
    return json.dumps({"claims": [{"text": text, "citations": list(citations)}],
                       "declined": False, "decline_reason": None})


def rewrite_reply(question):
    return json.dumps({"question": question})


class FakeProvider(Provider):
    """Returns queued replies in order, and records what it was asked."""

    name = "fake"

    def __init__(self, *replies, raises=None):
        self.replies = list(replies)
        self.raises = raises
        self.prompts = []

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        if self.raises:
            raise self.raises
        yield self.replies.pop(0) if self.replies else ""

    def check_ready(self):
        return None

    @property
    def calls(self):
        return len(self.prompts)


class TinyStore:
    """Two chunks in memory, with the pipeline's store interface
    (`backend.query_processor.Store`), ranked by inner product."""

    def __init__(self, chunks, vectors):
        self.chunks, self.vectors = chunks, vectors

    def __len__(self):
        return len(self.chunks)

    @property
    def sources(self):
        return list(dict.fromkeys(c.source for c in self.chunks))

    @property
    def total_words(self):
        return sum(len(c.text.split()) for c in self.chunks)

    def search(self, query_vector, k, query=None, min_similarity=None):
        scores = self.vectors @ np.asarray(query_vector, dtype="float32")
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order
                if min_similarity is None or scores[i] >= min_similarity]


@pytest.fixture
def store():
    """A tiny store - two chunks, real vectors."""
    chunks = [
        Chunk("Refunds are available within 30 days of purchase.",
              "refunds.pdf", 1, "refunds_page1_chunk0", 0, 8),
        Chunk("Employees accrue 25 days of paid annual leave each year.",
              "leave.pdf", 1, "leave_page1_chunk0", 0, 9),
    ]
    # Real embeddings: retrieval always searches now (the whole-index shortcut
    # went in 4.5), so the refund question must clear the similarity floor.
    from ingestion import embedder
    return TinyStore(chunks, embedder.embed([c.text for c in chunks]))


# --- Routing, end to end ---------------------------------------------------

def test_arithmetic_costs_no_api_call(store):
    provider = FakeProvider()
    plan = process("what is 25% of 800?", store=store, provider=provider)
    assert plan.trace.route.name == router.CALCULATE
    assert plan.trace.api_calls == 0
    assert provider.calls == 0
    assert "200" in answer_now(plan)


def test_general_question_works_without_any_documents():
    """The whole point of routing: this used to be impossible."""
    provider = FakeProvider(answer_reply("Transformers are a neural architecture."))
    plan = process("explain transformers", store=None, provider=provider)
    assert plan.trace.route.name == router.DIRECT
    assert plan.sources == []
    assert answer_now(plan) == "Transformers are a neural architecture."


def test_direct_answer_prompt_forbids_citations():
    provider = FakeProvider("...")
    plan = process("explain transformers", store=None, provider=provider)
    answer_now(plan)
    system, _ = provider.prompts[-1]
    assert "nothing to cite" in system.lower()


def test_document_question_retrieves_and_cites(store):
    provider = FakeProvider(INTENT, FACETS, answer_reply("Refunds are available within 30 days.", 1))
    plan = process("what is the refund window?", store=store, provider=provider)
    assert plan.trace.route.name == router.RETRIEVAL
    assert plan.sources, "should have retrieved something"
    assert answer_now(plan) == "Refunds are available within 30 days. [1]"
    assert plan.trace.answer.cited == [1]
    system, prompt = provider.prompts[-1]
    assert "[1]" in prompt, "excerpts must be numbered for citation"
    assert "cit" in system.lower()


def test_empty_question_asks_for_one(store):
    plan = process("   ", store=store, provider=FakeProvider())
    assert plan.message
    assert plan.stream is None


def test_generation_sees_the_original_wording(store):
    """Cleaning is for retrieval; the model gets what the user typed."""
    provider = FakeProvider(answer_reply("Transformers are..."))
    plan = process("  explain   TRANSFORMERS  ", store=None, provider=provider)
    answer_now(plan)
    _, prompt = provider.prompts[-1]
    assert "TRANSFORMERS" in prompt


# --- The trace is the record both the UI and evaluation read ---------------

def test_trace_records_how_it_decided(store):
    provider = FakeProvider('{"intent":"document_query","requires_retrieval":true}', "x")
    plan = process("what is the refund window?", store=store, provider=provider)
    trace = plan.trace
    assert trace.intent.method in ("heuristic", "llm", "fallback")
    assert trace.route.reason
    assert "classify" in trace.timings
    assert trace.total_seconds >= 0


def test_api_calls_are_counted(store):
    provider = FakeProvider(INTENT, FACETS, answer_reply("x", 1))
    plan = process("what is the refund window?", store=store, provider=provider)
    answer_now(plan)
    # One to classify, one to read the facets, one to answer.
    assert plan.trace.api_calls == 3


def test_heuristic_route_counts_one_call_only(store):
    provider = FakeProvider(FACETS, "A summary.")
    plan = process("summarize this document", store=store, provider=provider)
    assert plan.trace.intent.method == "heuristic"
    assert plan.trace.api_calls == 2, "no classification call should have been spent (facets and the answer only)"


# --- When retrieval finds nothing -----------------------------------------

def test_empty_retrieval_of_a_filing_question_declines_without_an_answer_call(store, monkeypatch):
    """5.4: the filing does not say; it is not answered from the model's memory."""
    from backend import refusal

    monkeypatch.setattr("backend.query_processor.retrieve", lambda *a, **k: [])
    provider = FakeProvider('{"intent":"document_query","requires_retrieval":true}', FACETS)
    plan = process("what is the airspeed velocity of an unladen swallow?", store=store, provider=provider)
    assert plan.trace.route.name == router.RETRIEVAL
    assert plan.trace.answer.declined and answer_now(plan) == refusal.NOTHING_FOUND
    assert provider.calls == 2, "classify and facets; no answer call"


def test_empty_retrieval_of_a_greeting_is_still_answered_directly(store, monkeypatch):
    monkeypatch.setattr("backend.query_processor.retrieve", lambda *a, **k: [])
    provider = FakeProvider('{"intent":"unknown","requires_retrieval":false}', FACETS, answer_reply("Hello."))
    plan = process("hello there", store=store, provider=provider)
    if plan.trace.route.downgraded_from:
        assert plan.trace.route.name == router.DIRECT
        assert any("nothing in the documents" in n for n in plan.trace.notes)


# --- Rewriting -------------------------------------------------------------

HISTORY = [{"question": "Explain Transformers.", "answer": "They use attention."}]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("what about its limitations?", True),
        ("and why is that?", True),
        ("why?", True),
        ("tell me more about that", True),
        ("what is the refund policy for digital goods?", False),
        ("explain how attention works in detail", False),
    ],
)
def test_only_dependent_questions_are_rewritten(query, expected):
    assert needs_rewriting(query, HISTORY) is expected


def test_no_history_means_no_rewrite():
    assert not needs_rewriting("what about its limitations?", [])


def test_rewrite_resolves_the_reference():
    provider = FakeProvider(rewrite_reply("What are the limitations of Transformers?"))
    result = rewrite("what about its limitations?", HISTORY, provider=provider)
    assert result.changed
    assert "Transformers" in result.query
    assert result.original == "what about its limitations?"


def test_rewrite_that_looks_like_an_answer_is_rejected():
    """A model that answers instead of rewriting must not poison the search."""
    provider = FakeProvider(rewrite_reply("Transformers have several limitations. " * 10))
    result = rewrite("what about its limitations?", HISTORY, provider=provider)
    assert not result.changed
    assert result.query == "what about its limitations?"
    assert "unusable" in result.reason


def test_multiline_rewrite_is_rejected():
    provider = FakeProvider("Here is the rewrite:\nWhat are the limitations?")
    result = rewrite("what about its limitations?", HISTORY, provider=provider)
    assert not result.changed


def test_rewrite_failure_falls_back_to_the_original():
    provider = FakeProvider(raises=RuntimeError("network gone"))
    result = rewrite("what about its limitations?", HISTORY, provider=provider)
    assert not result.changed
    assert result.query == "what about its limitations?"


def test_standalone_question_never_costs_a_call():
    provider = FakeProvider("something")
    result = rewrite("what is the refund policy?", HISTORY, provider=provider)
    assert provider.calls == 0
    assert not result.changed


# --- What a question cost (ROADMAP 1.7) --------------------------------------

class BilledFake(FakeProvider):
    """Reports usage for every call, the way Groq does on its last chunk."""

    def __init__(self, *replies, model=config.GROQ_CHEAP_MODEL):
        super().__init__(*replies)
        self.model = model

    def stream(self, system, prompt):
        yield from super().stream(system, prompt)
        self._report_usage({"model": self.model, "prompt_tokens": 1000, "cached_tokens": 200,
                            "completion_tokens": 500, "reasoning_tokens": 300})


@pytest.mark.roadmap("1.7")
def test_every_call_is_recorded_with_its_tokens_and_cost(store):
    provider = BilledFake(INTENT, FACETS, answer_reply("x", 1))
    plan = process("what is the refund window?", store=store, provider=provider)
    answer_now(plan)
    trace = plan.trace
    assert len(trace.usage) == trace.api_calls == 3
    assert trace.tokens == {"prompt_tokens": 3000, "cached_tokens": 600,
                            "completion_tokens": 1500, "reasoning_tokens": 900}
    one_call = (800 * 0.075 + 200 * 0.037 + 500 * 0.30) / 1_000_000
    assert trace.cost == pytest.approx(3 * one_call)


@pytest.mark.roadmap("1.7")
def test_the_streamed_answer_counts_toward_latency(store):
    plan = process("explain transformers", store=None, provider=BilledFake(answer_reply("Transformers are...")))
    assert "answer" not in plan.trace.timings, "nothing has been generated yet"
    answer_now(plan)
    assert "answer" in plan.trace.timings
    assert plan.trace.total_seconds == pytest.approx(sum(plan.trace.timings.values()))


@pytest.mark.roadmap("1.7")
def test_cost_is_unknown_not_zero_when_a_model_has_no_price(store):
    plan = process("explain transformers", store=None, provider=BilledFake(answer_reply("x"), model="some/unpriced-model"))
    answer_now(plan)
    assert plan.trace.cost is None


@pytest.mark.roadmap("1.7")
def test_cost_is_unknown_when_a_call_reported_no_usage(store):
    plan = process("explain transformers", store=None, provider=FakeProvider(answer_reply("x")))
    answer_now(plan)
    assert plan.trace.api_calls == 1 and plan.trace.usage == [] and plan.trace.cost is None


@pytest.mark.roadmap("1.7")
def test_metering_never_touches_the_shared_provider(store):
    provider = BilledFake(answer_reply("x"), answer_reply("x"))
    first = process("explain transformers", store=None, provider=provider)
    second = process("explain transformers", store=None, provider=provider)
    answer_now(first)
    answer_now(second)
    assert provider.usage_sink is None
    assert len(first.trace.usage) == len(second.trace.usage) == 1


# --- Structured answers (ROADMAP 3.3) ----------------------------------------

@pytest.mark.roadmap("3.3")
def test_the_answer_is_kept_as_data_and_sent_as_its_text(store):
    plan = process("what is the refund window?", store=store,
                   provider=FakeProvider(INTENT, FACETS, answer_reply("Refunds are available within 30 days.", 1)))
    assert plan.trace.answer is None, "nothing is generated until the stream runs"
    pieces = list(plan.stream())
    assert "".join(pieces) == plan.trace.answer.text()
    assert plan.trace.invalid == []


@pytest.mark.roadmap("3.3")
def test_an_invalid_answer_is_asked_for_again_and_counted(store):
    uncited = answer_reply("Refunds are available within 30 days.")
    provider = FakeProvider(INTENT, FACETS, uncited, answer_reply("Refunds are available within 30 days.", 1))
    plan = process("what is the refund window?", store=store, provider=provider)
    assert answer_now(plan) == "Refunds are available within 30 days. [1]"
    assert len(plan.trace.invalid) == 1
    assert plan.trace.invalid[0]["schema"] == "Answer" and plan.trace.invalid[0]["retried"]
    assert "at least one excerpt" in plan.trace.invalid[0]["error"]
    assert "at least one excerpt" in provider.prompts[-1][1], "the model is told what was wrong"
    assert plan.trace.api_calls == provider.calls == 4


@pytest.mark.roadmap("3.3")
def test_an_answer_that_never_validates_is_said_plainly(store):
    provider = FakeProvider(INTENT, FACETS, "Refunds within 30 days [1].", "Refunds within 30 days [1].")
    plan = process("what is the refund window?", store=store, provider=provider)
    assert answer_now(plan) == UNREADABLE
    assert plan.trace.answer is None
    assert [e["retried"] for e in plan.trace.invalid] == [True, False]
    assert any("did not validate" in n for n in plan.trace.notes)
    assert plan.trace.api_calls == provider.calls == 4


@pytest.mark.roadmap("3.3")
def test_a_direct_answer_may_not_cite(store):
    provider = FakeProvider(answer_reply("Transformers use attention.", 1),
                            answer_reply("Transformers use attention."))
    plan = process("explain transformers", store=None, provider=provider)
    assert answer_now(plan) == "Transformers use attention."
    assert "no excerpts to cite" in plan.trace.invalid[0]["error"]


@pytest.mark.roadmap("3.3")
def test_a_decline_is_an_answer(store):
    declined = json.dumps({"claims": [], "declined": True,
                           "decline_reason": "The excerpts do not give a refund window for gift cards."})
    plan = process("what is the refund window for gift cards?", store=store,
                   provider=FakeProvider(INTENT, FACETS, declined))
    assert answer_now(plan) == "The filing does not say a refund window for gift cards."  # 5.4's wording
    assert plan.trace.answer.declined


@pytest.mark.roadmap("3.3")
def test_a_rewrite_that_never_validates_searches_the_original():
    provider = FakeProvider(rewrite_reply(""), rewrite_reply("   "))
    result = rewrite("what about its limitations?", HISTORY, provider=provider)
    assert not result.changed and result.query == "what about its limitations?"
    assert result.reason == "the rewrite did not validate"
    assert provider.calls == 2
