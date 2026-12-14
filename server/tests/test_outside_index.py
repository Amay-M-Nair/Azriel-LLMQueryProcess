"""Declining a year no stored filing can report, before any search (NEO, R3).

Part of ROADMAP 5.4's refusal path.
"""

import json

import pytest

from backend import filters, refusal
from backend.query_processor import answer_now, process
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


def test_the_pipeline_declines_without_searching_or_answering(monkeypatch):
    from tests.test_facets import Queue
    from tests.test_facets import Store as OneExcerpt

    class Index(OneExcerpt):
        narrowed = False

        def filings(self):
            return FILINGS

    searched = []
    monkeypatch.setattr("backend.query_processor.retrieve", lambda *a, **k: searched.append(1) or [])
    old = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2019, "fiscal_period": "FY"}], "metric": None})
    provider = Queue(old)
    plan = process("What were Apple's net sales in fiscal 2019?", store=Index(), provider=provider)
    text = answer_now(plan)
    assert text.startswith(refusal.OPENING + ":") and searched == []
    assert plan.trace.answer.declined and plan.trace.retrieved == []
    assert len(provider.prompts) == 1, "the facets call only: no answer call"

    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    plan = process("What were Apple's net sales in fiscal 2019?", store=Index(), provider=Queue(old, "{}"))
    assert len(searched) == 1, "off, the question goes on to the search"
    assert answer_now(plan) == refusal.NOTHING_FOUND, "which found nothing here: declined (5.4)"
