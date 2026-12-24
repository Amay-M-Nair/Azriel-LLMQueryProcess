"""Declining a year no stored filing can report, before any search (NEO, R3)."""

import pytest

from backend import filters, refusal
from backend.query_processor import answer_now, process
from tests.fakes import FakeProvider, FilingStore, facets_reply
from tests.test_filters import FILINGS, Store, asked
from utils import config

pytestmark = pytest.mark.roadmap("5.4")
# AAPL holds fiscal 2025-2026 in FILINGS: its comparatives reach 2023, its outlook 2027.


def why(*periods, store=None):
    return filters.outside_index(asked(*periods), store or Store())


def test_a_year_beyond_every_comparative_and_outlook_is_declined():
    assert "AAPL for fiscal 2025-2026" in why(("AAPL", 2019, "FY"))
    assert "AAPL fiscal 2028" in why(("AAPL", 2028, None))


def test_a_year_a_filing_can_still_speak_to_is_searched():
    assert why(("AAPL", 2023, "FY")) is None, "the fiscal 2025 10-K reports 2023 beside it"
    assert why(("AAPL", 2027, None)) is None, "the newest filing's outlook speaks to the next year"
    assert why(("AAPL", 2026, "Q2")) is None, "a held year with a quarter not stored: the search decides"


def test_only_when_every_period_is_out_of_reach():
    assert why(("AAPL", 2019, "FY"), ("AAPL", 2026, "FY")) is None
    assert "MSFT fiscal 2019" in why(("AAPL", 2019, "FY"), ("MSFT", 2019, "FY"))


def test_a_period_without_a_year_or_company_or_with_an_unknown_company_is_searched():
    assert why(("AAPL", None, "Q3")) is None
    assert why((None, 2019, "FY")) is None
    assert why(("JPM", 2019, "FY")) is None, "a company with no filings in the index is not for this rule"
    assert filters.outside_index(None, Store()) is None
    assert filters.outside_index(asked(), Store()) is None


def test_the_readers_choice_is_left_alone():
    assert why(("AAPL", 2019, "FY"), store=Store(narrowed=True)) is None


def test_the_pipeline_declines_without_searching_or_answering(plain_search, monkeypatch):
    question, old = "What were Apple's net sales in fiscal 2019?", facets_reply(("AAPL", 2019, "FY"))
    store, provider = FilingStore(filings=FILINGS), FakeProvider(old)
    plan = process(question, store=store, provider=provider)
    assert answer_now(plan).startswith(refusal.OPENING + ":") and store.searched == []
    assert plan.trace.answer.declined and provider.stages == ["facets"], "no answer call"

    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    plan = process(question, store=store, provider=FakeProvider(old))
    assert len(store.searched) == 1, "off, the question goes on to the search"
    assert answer_now(plan) == refusal.NOTHING_FOUND
