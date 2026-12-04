"""Searching only the filings a question asks about (ROADMAP 4.3).

Done when: the filter ablation row is filled. The rules are checked here on a
made-up index; the row is `evaluation/results/facet_filters.json`, and the
last check skips (keeping 4.3 unticked) until that run exists.
"""

import json

import pytest

from backend import filters
from backend.query_processor import answer_now, process
from schemas import QueryFacets
from utils import config

pytestmark = pytest.mark.roadmap("4.3")

FILINGS = [  # accession, ticker, form, fiscal year, fiscal period
    ("a-fy25", "AAPL", "10-K", 2025, "FY"), ("a-q3-25", "AAPL", "10-Q", 2025, "Q3"),
    ("a-q1-26", "AAPL", "10-Q", 2026, "Q1"), ("a-q3-26", "AAPL", "10-Q", 2026, "Q3"),
    ("a-fy26", "AAPL", "10-K", 2026, "FY"), ("m-fy26", "MSFT", "10-K", 2026, "FY"),
]


class Store:
    narrowed = False

    def __init__(self, narrowed=False):
        self.narrowed = narrowed
        self.searched_with = "not searched"

    def filings(self):
        return FILINGS


def asked(*periods) -> QueryFacets:
    return QueryFacets(periods=[{"ticker": t, "fiscal_year": y, "fiscal_period": p} for t, y, p in periods],
                       metric=None)


def chosen(*periods, store=None):
    f = filters.filters_for(asked(*periods), store or Store()).filters
    return sorted(f.accessions) if f else None


def test_a_named_period_is_its_own_filing():
    assert chosen(("AAPL", 2026, "FY")) == ["a-fy26"]
    assert chosen(("AAPL", 2026, "Q3")) == ["a-q3-26"]


def test_q4_is_the_years_10k_and_its_q3_10q():
    assert chosen(("AAPL", 2026, "Q4")) == ["a-fy26", "a-q3-26"]


def test_partial_periods():
    assert chosen(("AAPL", 2026, None)) == ["a-fy26", "a-q1-26", "a-q3-26"], "a year is all its filings"
    assert chosen(("AAPL", None, "Q3")) == ["a-q3-26"], "a quarter with no year is the newest"
    assert chosen(("AAPL", None, None)) == ["a-fy25", "a-fy26", "a-q1-26", "a-q3-25", "a-q3-26"]
    assert chosen((None, 2026, "FY")) == ["a-fy26", "m-fy26"], "no company: every company's"


def test_a_comparison_searches_every_period_it_names():
    assert chosen(("AAPL", 2025, "FY"), ("AAPL", 2026, "FY")) == ["a-fy25", "a-fy26"]
    assert chosen(("AAPL", 2026, "FY"), ("MSFT", 2026, "FY")) == ["a-fy26", "m-fy26"]


def test_when_nothing_matches_the_search_is_not_narrowed():
    assert chosen(("AAPL", 2019, "FY")) is None, "a year the index does not hold"
    assert chosen(("AAPL", 2019, "FY"), ("AAPL", 2026, "FY")) == ["a-fy26"], "the matching periods still count"
    assert filters.filters_for(None, Store()).filters is None
    assert filters.filters_for(asked(), Store()).filters is None


def test_the_readers_choice_wins():
    result = filters.filters_for(asked(("AAPL", 2026, "FY")), Store(narrowed=True))
    assert result.filters is None and result.reason == "the reader chose the filings"


def test_the_pipeline_searches_with_the_filter(monkeypatch):
    from tests.test_facets import ANSWER, Queue
    from tests.test_facets import Store as OneExcerpt

    class Index(OneExcerpt):
        narrowed = False

        def filings(self):
            return FILINGS

    seen = []
    monkeypatch.setattr("backend.query_processor.retrieve",
                        lambda store, q, k, filters=None: seen.append(filters) or store.search(None, k))
    q4 = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "Q4"}], "metric": None})
    plan = process("What were Apple's net sales in Q4 fiscal 2026?", store=Index(), provider=Queue(q4, ANSWER))
    answer_now(plan)
    assert sorted(seen[-1].accessions) == ["a-fy26", "a-q3-26"]
    assert plan.trace.filter.reason == "2 filing(s) asked about"

    monkeypatch.setattr(config, "FACET_FILTERS", False)
    answer_now(process("What were Apple's net sales in Q4 fiscal 2026?", store=Index(), provider=Queue(q4, ANSWER)))
    assert seen[-1] is None, "off, the search is not narrowed"


def test_the_filter_row_exists():
    path = config.PROJECT_ROOT / "evaluation" / "results" / "facet_filters.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.evaluate --name \"Metadata filters (4.3)\" --out facet_filters")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["metrics"]["recall_at_5"]["n"] == 89 and "faithfulness" in result["metrics"]
