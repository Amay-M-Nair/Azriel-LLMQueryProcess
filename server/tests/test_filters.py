"""Searching only the filings a question asks about (ROADMAP 4.3).

Done when: the filter ablation row is filled. The rules are checked here on a
made-up index; the row is `evaluation/results/facet_filters.json`, and the
last check skips (keeping 4.3 unticked) until that run exists.
"""

import json
from datetime import date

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
    assert chosen((None, 2026, "FY")) == ["a-fy26", "m-fy26"], "no company: every company's"


def test_no_date_at_all_asks_about_now(monkeypatch):
    assert chosen(("AAPL", None, None)) == ["a-fy26"], "the newest 10-K"
    later, new = Store(), Store()
    later.filings = lambda: [*FILINGS, ("a-q1-27", "AAPL", "10-Q", 2027, "Q1")]
    assert chosen(("AAPL", None, None), store=later) == ["a-fy26", "a-q1-27"], "and the 10-Qs since"
    new.filings = lambda: [f for f in FILINGS if f[4] != "FY"]
    assert chosen(("AAPL", None, None), store=new) == ["a-q1-26", "a-q3-25", "a-q3-26"], "no 10-K yet: every filing"
    assert chosen(("AAPL", None, None), ("AAPL", 2025, "FY")) == ["a-fy25", "a-fy26"], "beside a period it does name"
    monkeypatch.setattr(config, "DATED_PERIODS", False)
    assert chosen(("AAPL", None, None)) == ["a-fy25", "a-fy26", "a-q1-26", "a-q3-25", "a-q3-26"]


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


# --- Periods given by their dates (NEO, "A period given by its date") ---------------------------

ENDS = {"a-fy25": date(2025, 9, 27), "a-q3-25": date(2025, 6, 28), "a-q1-26": date(2025, 12, 27),
        "a-q3-26": date(2026, 6, 27), "a-fy26": date(2026, 9, 26), "m-fy26": date(2026, 6, 30)}


class Dated(Store):
    def period_ends(self):
        return ENDS


def matched(question, *periods, store=None):
    read = filters.dated(question, asked(*periods), store or Dated())
    return [(p.ticker, p.fiscal_year, p.fiscal_period) for p in read.periods]


def test_a_period_given_by_its_date_is_the_filing_that_ends_then():
    q = "What were Apple's net sales for the three months ended December 27, 2025?"
    assert matched(q, ("AAPL", 2025, "Q4")) == [("AAPL", 2026, "Q1")], "the calendar's fourth quarter is Apple's first"
    assert matched("Apple's cash as of June 30, 2026?", ("AAPL", 2026, None)) == [("AAPL", 2026, "Q3")], \
        "a 52-week year ends days from the month's end people name"
    assert matched("Microsoft's assets at 30 June 2026?", ("MSFT", 2026, "Q2")) == [("MSFT", 2026, "FY")]


def test_both_years_of_a_dated_comparison_are_matched():
    q = "What was operating income for the three months ended June 27, 2026 and 2025?"
    assert matched(q, ("AAPL", 2026, "Q2"), ("AAPL", 2025, "Q2")) == [("AAPL", 2026, "Q3"), ("AAPL", 2025, "Q3")]
    q = "What was operating income for the three months ended June 27, 2026, and how did it change from a year before?"
    assert matched(q, ("AAPL", 2026, "Q2"), ("AAPL", 2025, "Q2")) == [("AAPL", 2026, "Q3"), ("AAPL", 2025, "Q3")], \
        "the year before moves with the period it is measured from"


def test_a_quarter_that_ends_with_the_year_is_its_fourth():
    q = "What were Apple's net sales for the quarter ended September 26, 2026?"
    assert matched(q, ("AAPL", 2026, "Q3")) == [("AAPL", 2026, "Q4")], "no filing of its own: the year and nine months"


@pytest.mark.parametrize("question, periods", [
    ("What did Apple announce on June 27, 2026?", [("AAPL", 2026, None)]),                        # a day, not a period
    ("Apple's cash as of March 28, 2026?", [("AAPL", 2026, "Q2")]),                               # no filing ends then
    ("Apple's net sales for the year ended September 26, 2026?", [("AAPL", 2026, "FY")]),         # read right already
    ("What were Apple's net sales in fiscal 2026?", [("AAPL", 2026, "FY")]),                      # no date
    ("Net sales for the quarter ended June 31, 2026?", [("AAPL", 2026, "Q3")]),                   # no such day
    ("Cash as of June 27, 2026?", [(None, 2026, None)]),                                          # whose is not said
])
def test_otherwise_the_reading_stays(question, periods):
    assert matched(question, *periods) == periods


def settled(question, *periods, store=None):
    read = filters.settled(question, asked(*periods), store or Dated())
    return [(p.ticker, p.fiscal_year, p.fiscal_period) for p in read.periods]


def test_a_year_with_no_quarter_is_its_10k():
    assert settled("What were Apple's iPhone sales in fiscal 2026?", ("AAPL", 2026, None)) == [("AAPL", 2026, "FY")]
    assert settled("Apple against Microsoft in 2026?", ("AAPL", 2026, None), ("MSFT", 2026, None)) == [
        ("AAPL", 2026, "FY"), ("MSFT", 2026, "FY")]
    assert settled("Apple in 2026?", ("AAPL", 2026, None), ("AAPL", 2026, "FY")) == [("AAPL", 2026, "FY")], "once"
    year_open = [f for f in FILINGS if f[0] != "a-fy26"]
    store = Dated()
    store.filings = lambda: year_open
    assert settled("What were Apple's sales in fiscal 2026?", ("AAPL", 2026, None), store=store) == [("AAPL", 2026, None)], \
        "a year still open has only its 10-Qs"


@pytest.mark.parametrize("question, periods", [
    ("What were iPad sales in fiscal 2026?", [(None, 2026, "FY")]),                       # a product, no company
    ("What were iPad sales in the third quarter of 2026?", [(None, 2026, None)]),         # part of a year: all its filings
    ("How does Apple define its fiscal year?", [("AAPL", None, None)]),
    ("Did Apple's sales grow from 2025 to 2026?", [("AAPL", 2025, "FY"), ("AAPL", 2026, "FY")]),
    ("What has the company made since 1886?", []),                                        # no filing is of that year
    ("What is an Applesauce recall?", []),                                                # not the company's name
])
def test_a_question_the_model_read_no_period_in_keeps_what_its_words_give(question, periods):
    assert settled(question) == periods


def test_what_the_model_did_read_is_not_added_to():
    assert settled("What were Apple's sales in fiscal 2026, and in 2025?", ("AAPL", 2026, "FY")) == [("AAPL", 2026, "FY")]


@pytest.mark.parametrize("question", ["What did Apple earn in the first half of fiscal 2026?",
                                      "Apple's net sales by quarter in fiscal 2026?",
                                      "What were Apple's year-to-date sales in fiscal 2026?",
                                      "Apple's sales in the first six months of 2026?"])
def test_a_part_of_a_year_keeps_every_filing_of_it(question):
    assert settled(question, ("AAPL", 2026, None)) == [("AAPL", 2026, None)]


def test_the_calendar_says_when_the_periods_asked_about_ended():
    year = ("AAPL fiscal 2026: Q1 ended December 27, 2025; Q3 ended June 27, 2026; the year ended September 26, 2026")
    assert filters.calendar(asked(("AAPL", 2026, "Q4"), ("AAPL", 2026, "FY")), Dated()) == [year], "once each"
    assert filters.calendar(asked(("AAPL", None, "Q3")), Dated()) == [year], "no year: the newest held"
    assert filters.calendar(asked(("MSFT", 2026, "FY"), ("AAPL", 2025, None)), Dated()) == [
        "MSFT fiscal 2026: the year ended June 30, 2026",
        "AAPL fiscal 2025: Q3 ended June 28, 2025; the year ended September 27, 2025"]
    assert filters.calendar(asked(("AAPL", 2019, "FY"), (None, 2026, None)), Dated()) == []
    assert filters.calendar(None, Dated()) == [] and filters.calendar(asked(("AAPL", 2026, "Q4")), Store()) == []


def test_a_store_without_dates_changes_nothing():
    assert matched("Apple's cash as of June 27, 2026?", ("AAPL", 2026, None), store=Store()) == [("AAPL", 2026, None)]
    assert filters.dated("as of June 27, 2026", None, Dated()) is None


def test_the_pipeline_searches_the_filing_the_date_names(monkeypatch):
    from tests.test_facets import ANSWER, Queue
    from tests.test_facets import Store as OneExcerpt

    class Index(OneExcerpt):
        narrowed = False

        def filings(self):
            return FILINGS

        def period_ends(self):
            return ENDS

    seen = []
    monkeypatch.setattr("backend.query_processor.retrieve",
                        lambda store, q, k, filters=None: seen.append(filters) or store.search(None, k))
    misread = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2025, "fiscal_period": "FY"}], "metric": None})
    question = "What were Apple's net sales for the three months ended December 27, 2025?"
    plan = process(question, store=Index(), provider=Queue(misread, ANSWER))
    answer_now(plan)
    assert seen[-1].accessions == ("a-q1-26",) and any("date" in note for note in plan.trace.notes)

    monkeypatch.setattr(config, "DATED_PERIODS", False)
    answer_now(process(question, store=Index(), provider=Queue(misread, ANSWER)))
    assert seen[-1].accessions == ("a-fy25",), "off, the model's reading stands"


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
