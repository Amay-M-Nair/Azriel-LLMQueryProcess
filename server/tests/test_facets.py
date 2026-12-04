"""Question facets: the companies, periods and figure a question asks about.

Built after 3.3 at the owner's request (NEO), for 4.3's metadata filters. Read
on the retrieval route, recorded, and scored against the golden `about`;
nothing is filtered on them yet.
"""

import json

import pytest
from pydantic import ValidationError

from backend import facets
from backend.llm import ProviderError
from backend.providers.base import Provider
from backend.query_processor import answer_now, process
from evaluation import answers, golden
from schemas import QueryFacets
from utils import config, prompts

APPLE_FY2026 = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "FY"}],
                           "metric": "net income"})


class Queue(Provider):
    """Replies in turn, and keeps (system, prompt) for each call."""

    name = "fake"

    def __init__(self, *replies, raises=None):
        self.replies, self.raises, self.prompts = list(replies), raises, []

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        if self.raises:
            raise self.raises
        yield self.replies.pop(0)

    def check_ready(self):
        return None


# --- The schema -------------------------------------------------------------------

def test_tickers_are_the_tracked_companies_or_null():
    schema = QueryFacets.response_schema()
    ticker = schema["$defs"]["AskedPeriod"]["properties"]["ticker"]["anyOf"]
    assert ticker == [{"enum": list(config.COMPANY_NAMES), "type": "string"}, {"type": "null"}]
    assert schema["required"] == ["periods", "metric"]
    assert schema["$defs"]["AskedPeriod"]["additionalProperties"] is False


@pytest.mark.parametrize("bad", [
    {"ticker": "TSLA", "fiscal_year": 2026, "fiscal_period": "FY"},      # not tracked
    {"ticker": "AAPL", "fiscal_year": 26, "fiscal_period": "FY"},        # not a year
    {"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "H1"},      # not a period
    {"ticker": "AAPL", "fiscal_year": "2026", "fiscal_period": "FY"},    # a string
    {"ticker": "AAPL", "fiscal_year": 2026},                             # a field missing
])
def test_a_wrong_period_does_not_validate(bad):
    with pytest.raises(ValidationError):
        QueryFacets.parse(json.dumps({"periods": [bad], "metric": None}))


def test_nulls_and_an_empty_metric_are_allowed():
    reply = QueryFacets.parse('{"periods": [{"ticker": null, "fiscal_year": null, "fiscal_period": null}], '
                              '"metric": ""}')
    assert reply.keys() == {(None, None, None)} and reply.metric is None


# --- Reading them -----------------------------------------------------------------

def test_the_model_reads_them_from_the_question():
    provider = Queue(APPLE_FY2026)
    read = facets.extract("What was Apple's net income for fiscal 2026?", provider)
    assert read.result.keys() == {("AAPL", 2026, "FY")} and read.result.metric == "net income"
    assert read.cost_a_call
    system, prompt = provider.prompts[0]
    assert "Apple's net income for fiscal 2026" in prompt
    assert "AAPL: Apple" in system and "January 31" in system, "the companies and their fiscal years"


def test_the_prompt_says_never_to_guess_a_year():
    system, _ = prompts.facets_prompt("How does JPMorgan define its overhead ratio?")
    assert "Never guess a year" in system


def test_an_invalid_reply_is_asked_again_then_left_unknown():
    provider = Queue('{"periods": "AAPL"}', '{"companies": ["AAPL"]}')
    read = facets.extract("What was Apple's net income for fiscal 2026?", provider)
    assert read.result is None and read.reason == "the facets did not validate"
    assert len(provider.prompts) == 2 and not read.cost_a_call, "counted as invalid replies, not again here"


def test_a_failed_call_never_sinks_the_question():
    read = facets.extract("Apple's net income?", Queue(raises=ProviderError("rate limited")))
    assert read.result is None and read.reason == "facets call failed"


def test_no_provider_means_no_facets():
    assert facets.extract("Apple's net income?").result is None


# --- In the pipeline ----------------------------------------------------------------

class Store:
    """One excerpt, found for any question."""

    sources = ["AAPL 10-K FY2026"]
    total_words = 10

    def __len__(self):
        return 1

    def search(self, query_vector, k, query=None, min_similarity=None):
        from ingestion.chunker import Chunk
        return [(Chunk("Net income | 132,175", "AAPL 10-K FY2026", 1, "c0", 0, 20), 0.9)]


ANSWER = json.dumps({"claims": [{"text": "Net income was $132,175 million.", "citations": [1]}],
                     "declined": False, "decline_reason": None})


def test_the_retrieval_route_reads_and_records_them(monkeypatch):
    monkeypatch.setattr("backend.query_processor.retrieve", lambda store, q, k, filters=None: store.search(None, k))
    provider = Queue(APPLE_FY2026, ANSWER)
    plan = process("What was Apple's net income for fiscal 2026?", store=Store(), provider=provider)
    answer_now(plan)
    assert plan.trace.facets.result.keys() == {("AAPL", 2026, "FY")}
    assert plan.trace.api_calls == 2 and "facets" in plan.trace.timings
    assert "AAPL: Apple" in provider.prompts[0][0], "facets are read before the answer is written"


def test_a_direct_answer_reads_none():
    provider = Queue('{"claims": [{"text": "A transformer is a neural network.", "citations": []}], '
                     '"declined": false, "decline_reason": null}')
    plan = process("explain transformers", store=None, provider=provider)
    answer_now(plan)
    assert plan.trace.facets is None and plan.trace.api_calls == 1


# --- Scored against the golden set --------------------------------------------------

def case(id, *about):
    return golden.GoldenCase(id=id, type="table_lookup", question="What was it?", answer="x",
                             spans=[{"accession": "0000320193-26-000026", "start_char": 0, "end_char": 1, "quote": "x"}],
                             about=[{"ticker": t, "fiscal_year": y, "fiscal_period": p} for t, y, p in about])


def record(*periods):
    return {"facets": {"periods": [{"ticker": t, "fiscal_year": y, "fiscal_period": p} for t, y, p in periods],
                       "metric": None}}


def test_a_fourth_quarter_covers_the_10k_and_the_q3_10q():
    assert answers.expand({("AAPL", 2026, "Q4")}) == {("AAPL", 2026, "Q4"), ("AAPL", 2026, "FY"),
                                                      ("AAPL", 2026, "Q3")}


def test_facets_are_scored_exact_consistent_and_by_company():
    cases = [case("q4", ("CVX", 2025, "Q4"), ("CVX", 2025, "FY"), ("CVX", 2025, "Q3")),
             case("no-year", ("JPM", 2025, "FY")),
             case("wrong-year", ("MSFT", 2026, "FY")),
             case("not-read", ("WMT", 2026, "FY"))]
    records = {"q4": record(("CVX", 2025, "Q4")),
               "no-year": record(("JPM", None, None)),       # the question gave none: fits
               "wrong-year": record(("MSFT", 2025, "FY")),   # contradicts the golden year
               "not-read": {"facets": None}}
    scored = answers.facets_summary(cases, records)
    assert scored["read"] == 3 and scored["not_read"] == 1
    assert scored["company"] == 1.0
    assert scored["exact"] == pytest.approx(1 / 3)
    assert scored["consistent"] == pytest.approx(2 / 3)
    assert {m["case_id"] for m in scored["misses"]} == {"no-year", "wrong-year"}
