"""Searching only the filings a question asks about (ROADMAP 4.3)."""

from datetime import date

import pytest

from backend import filters, rag
from backend.query_processor import answer_now, process
from ingestion.chunker import Chunk
from schemas import QueryFacets
from tests.fakes import FakeProvider, FakeStore, FilingStore, answer_reply, facets_reply
from utils import prompts

pytestmark = pytest.mark.roadmap("4.3")

FILINGS = [  # accession, ticker, form, fiscal year, fiscal period
    ("a-fy25", "AAPL", "10-K", 2025, "FY"), ("a-q3-25", "AAPL", "10-Q", 2025, "Q3"),
    ("a-q1-26", "AAPL", "10-Q", 2026, "Q1"), ("a-q3-26", "AAPL", "10-Q", 2026, "Q3"),
    ("a-fy26", "AAPL", "10-K", 2026, "FY"), ("m-fy26", "MSFT", "10-K", 2026, "FY"),
]


class Store(FakeStore):
    def __init__(self, narrowed=False):
        self.narrowed = narrowed

    def filings(self):
        return FILINGS


def asked(*periods) -> QueryFacets:
    return QueryFacets(periods=[{"ticker": t, "fiscal_year": y, "fiscal_period": p} for t, y, p in periods],
                       metric=None)


def chosen(*periods, store=None, question=""):
    f = filters.filters_for(asked(*periods), store or Store(), question).filters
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


def test_no_date_at_all_asks_about_now():
    assert chosen(("AAPL", None, None)) == ["a-fy26"], "the newest 10-K"
    later, new = Store(), Store()
    later.filings = lambda: [*FILINGS, ("a-q1-27", "AAPL", "10-Q", 2027, "Q1")]
    assert chosen(("AAPL", None, None), store=later) == ["a-fy26", "a-q1-27"], "and the 10-Qs since"
    new.filings = lambda: [f for f in FILINGS if f[4] != "FY"]
    assert chosen(("AAPL", None, None), store=new) == ["a-q1-26", "a-q3-25", "a-q3-26"], "no 10-K yet: every filing"
    assert chosen(("AAPL", None, None), ("AAPL", 2025, "FY")) == ["a-fy25", "a-fy26"], "beside a period it does name"


def test_a_comparison_searches_every_period_it_names():
    assert chosen(("AAPL", 2025, "FY"), ("AAPL", 2026, "FY")) == ["a-fy25", "a-fy26"]
    assert chosen(("AAPL", 2026, "FY"), ("MSFT", 2026, "FY")) == ["a-fy26", "m-fy26"]


def test_when_nothing_matches_the_search_is_not_narrowed():
    assert chosen(("JPM", 2026, "FY")) is None, "a company the index does not hold"
    assert chosen((None, 2019, "FY")) is None, "a year it does not hold, of no company"
    assert chosen((None, 2019, "FY"), ("AAPL", 2026, "FY")) == ["a-fy26"], "the matching periods still count"
    assert filters.filters_for(None, Store()).filters is None
    assert filters.filters_for(asked(), Store()).filters is None


@pytest.mark.parametrize("period, filings", [
    ((2027, None), ["a-fy26"]), ((2027, "Q3"), ["a-fy26"]),               # not filed yet: the newest speak to it
    ((2024, "FY"), ["a-fy25"]), ((2024, "Q3"), ["a-q3-25"]),              # printed as the year before
    ((2023, None), ["a-fy25"]),
])
def test_a_year_no_filing_is_of_is_asked_of_the_companys_filings_that_speak_to_it(period, filings):
    assert chosen(("AAPL", *period)) == filings


def test_an_unfiled_period_beside_a_filed_one_adds_nothing():
    assert chosen(("AAPL", 2026, "Q3"), ("AAPL", 2027, "FY")) == ["a-q3-26"]
    assert chosen(("AAPL", 2024, "FY"), ("AAPL", 2026, "FY")) == ["a-fy25", "a-fy26"], "an earlier year is printed in a later 10-K"


def test_an_outlook_for_the_year_under_way_is_in_the_last_10k_too():
    store = Store()
    store.filings = lambda: [f for f in FILINGS if f[0] != "a-fy26"]
    year = ("AAPL", 2026, None)
    assert chosen(year, store=store, question="What does Apple expect to spend in fiscal 2026?") == ["a-fy25", "a-q1-26", "a-q3-26"]
    assert chosen(year, store=store, question="What has Apple spent in fiscal 2026?") == ["a-q1-26", "a-q3-26"]
    assert chosen(year, question="What does Apple expect to spend in fiscal 2026?") == ["a-fy26", "a-q1-26", "a-q3-26"], \
        "a year with its 10-K is over"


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
    ("When do Apple's notes due May 2026 mature?", [("AAPL", 2026, None)]),                       # a date, not a period
    ("What has Apple bought since May 2026?", [("AAPL", 2026, None)]),
    ("What did Apple announce in May 2029?", [("AAPL", 2029, None)]),                             # no filing holds it
    ("Apple's cash as of March 28, 2026?", [("AAPL", 2026, "Q2")]),                               # no filing ends then
    ("Apple's net sales for the year ended September 26, 2026?", [("AAPL", 2026, "FY")]),         # read right already
    ("What were Apple's net sales in fiscal 2026?", [("AAPL", 2026, "FY")]),                      # no date
    ("Net sales for the quarter ended June 31, 2026?", [("AAPL", 2026, "Q3")]),                   # no such day
    ("Cash as of June 27, 2026?", [(None, 2026, None)]),                                          # whose is not said
])
def test_otherwise_the_reading_stays(question, periods):
    assert matched(question, *periods) == periods


@pytest.mark.parametrize("question, period", [
    ("Apple's net sales in the quarter ended December 2025?", (2026, "Q1")),
    ("How did Apple do in the June quarter of 2026?", (2026, "Q3")),
    ("Apple's cash at the end of June 2026?", (2026, "Q3")),
    ("Apple's cash as of 6/27/2026?", (2026, "Q3")), ("Apple's cash as of 2026-06-27?", (2026, "Q3")),
    ("Apple's net sales from April through June 2026?", (2026, "Q3")),
    ("Apple's net sales between late March and late June 2026?", (2026, "Q3")),
    ("Apple's net sales from March 29, 2026 to June 27, 2026?", (2026, "Q3")),
    ("Apple's net sales from July to September 2026?", (2026, "Q4")),                             # the year less nine months
    ("Apple's net sales for the year ended September 2026?", (2026, "FY")),
    ("Apple's net sales from October 2025 through September 2026?", (2026, "FY")),
])
def test_a_period_given_by_its_month_is_the_filing_that_ends_then(question, period):
    assert matched(question, ("AAPL", 2025, "Q2")) == [("AAPL", *period)]


@pytest.mark.parametrize("question", ["What did Apple launch in May 2026?", "What did Apple launch in June 2026?",
                                      "What did Apple announce on May 4, 2026?"])
def test_what_happened_in_a_month_is_in_its_quarters_report_and_the_years(question):
    assert matched(question, ("AAPL", 2026, "FY")) == [("AAPL", 2026, "Q3")]
    assert chosen(("AAPL", 2026, "Q3"), question=question) == ["a-fy26", "a-q3-26"]
    store = Store()
    store.filings = lambda: [f for f in FILINGS if f[0] != "a-fy26"]
    assert chosen(("AAPL", 2026, "Q3"), store=store, question=question) == ["a-fy25", "a-q1-26", "a-q3-26"], \
        "until the year's 10-K is filed, the newest reports"


def settled(question, *periods, store=None):
    read = filters.settled(question, asked(*periods), store or Dated())
    return [(p.ticker, p.fiscal_year, p.fiscal_period) for p in read.periods]


def since_the_10k():
    """The store once Apple's first quarter of fiscal 2027 is filed."""
    later = Dated()
    later.filings = lambda: [*FILINGS, ("a-q1-27", "AAPL", "10-Q", 2027, "Q1")]
    later.period_ends = lambda: {**ENDS, "a-q1-27": date(2026, 12, 26)}
    return later


@pytest.mark.parametrize("question, guessed, periods", [
    ("How have Apple's sales changed over the last two years?", [(2024, "FY"), (2023, "FY")], [(2026, "FY"), (2025, "FY")]),
    ("How did Apple's net income compare with last year?", [(2024, None), (2023, None)], [(2026, "FY"), (2025, "FY")]),
    ("What were Apple's sales in the third quarter?", [(2025, "Q3")], [(2026, "Q3")]),
    ("How did Apple's sales last quarter compare with a year earlier?", [(2025, "Q4"), (2024, "Q4")], [(2027, "Q1"), (2026, "Q1")]),
    ("How did Apple's sales last quarter compare with the quarter before?", [(2025, "Q4"), (2025, "Q3")], [(2027, "Q1"), (2026, "Q4")]),
    ("How did Apple's sales in 2025 compare with the year before?", [(2025, "FY"), (2024, "FY")], [(2025, "FY"), (2024, "FY")]),
    ("What has Apple said of the App Store?", [(2024, "FY")], [(2024, "FY")]),      # nothing says when: the reading stays
])
def test_a_question_that_gives_no_year_counts_from_the_newest_filing(question, guessed, periods):
    assert settled(question, *(("AAPL", *g) for g in guessed), store=since_the_10k()) == [("AAPL", *p) for p in periods]


def test_the_last_quarter_and_the_year_so_far_are_the_newest_filing():
    later = since_the_10k()
    guess = ("AAPL", None, "Q4")
    for question in ("What were Apple's sales last quarter?", "Apple's sales in its most recent quarter?",
                     "Apple's sales so far this year?"):
        assert settled(question, guess, store=later) == [("AAPL", 2027, "Q1")]
    assert settled("What were Apple's sales last quarter?", ("AAPL", None, None)) == [("AAPL", 2026, "Q4")], \
        "the 10-K is the newest: the quarter it ends with"
    assert settled("Apple's sales so far this year?", ("AAPL", None, None)) == [("AAPL", 2026, "FY")]
    assert settled("Apple's sales in the last quarter of 2025?", ("AAPL", 2025, "Q4"), store=later) == [("AAPL", 2025, "Q4")]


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
    assert filters.settled("as of June 27, 2026", None, Dated()) is None


def index():
    return FilingStore((Chunk("Net sales | 132,175", "AAPL 10-K FY2026", 1, "c0"), 0.9), filings=FILINGS, ends=ENDS)


def test_the_pipeline_searches_the_filing_the_date_names(plain_search):
    store, misread = index(), facets_reply(("AAPL", 2025, "FY"))
    plan = process("What were Apple's net sales for the three months ended December 27, 2025?", store=store,
                   provider=FakeProvider(misread, answer_reply("Net sales rose.", 1)))
    answer_now(plan)
    assert store.searched[-1].accessions == ("a-q1-26",) and any("date" in note for note in plan.trace.notes)


def test_the_pipeline_searches_with_the_filter(plain_search):
    store = index()
    plan = process("What were Apple's net sales in Q4 fiscal 2026?", store=store,
                   provider=FakeProvider(facets_reply(("AAPL", 2026, "Q4")), answer_reply("Net sales rose.", 1)))
    answer_now(plan)
    assert sorted(store.searched[-1].accessions) == ["a-fy26", "a-q3-26"]
    assert plan.trace.filter.reason == "2 filing(s) asked about"


def test_an_outlook_from_several_reports_is_the_newest_ones():
    old, new = (Chunk("We expect to spend $115 to $135 billion.", f"META {n}", 1, n, accession=n) for n in ("10-K", "10-Q"))
    ask = "How much does Meta expect to spend in 2026?"
    assert prompts.NEWEST_OUTLOOK in rag.build_prompt(ask, [(old, 0.9), (new, 0.8)])
    assert prompts.NEWEST_OUTLOOK not in rag.build_prompt(ask, [(old, 0.9)]), "one report has one outlook"
    assert prompts.NEWEST_OUTLOOK not in rag.build_prompt("How much did Meta spend in 2025?", [(old, 0.9), (new, 0.8)])
