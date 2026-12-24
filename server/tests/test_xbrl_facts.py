"""XBRL facts (NEO P6, built with 7.3): read from the filings, searched per question, given to the answer.

The extractor and the search run on made-up markup and rows; the migrations and the ingest are covered with
the other database tests (`test_db_schema`, `test_db_ingest`).
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from backend import facts, numeric_check as nc, query_processor
from backend.query_processor import QueryTrace
from db.store import Filters
from ingestion import facts as xbrl
from ingestion.chunker import Chunk
from utils import config
from utils.preprocessing import preprocess

pytestmark = pytest.mark.roadmap("7.3")

HEADER = """<ix:header>
<xbrli:context id="c-1"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier></xbrli:entity>
<xbrli:period><xbrli:startDate>2025-09-28</xbrli:startDate><xbrli:endDate>2026-09-26</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c-2"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier><xbrli:segment>
<xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">aapl:IPhoneMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
<xbrli:period><xbrli:startDate>2025-09-28</xbrli:startDate><xbrli:endDate>2026-09-26</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c-3"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier><xbrli:segment>
<xbrldi:typedMember dimension="us-gaap:RevenueRemainingPerformanceObligationExpectedTimingOfSatisfactionStartDateAxis"><us-gaap:x>2026-09-27</us-gaap:x></xbrldi:typedMember>
</xbrli:segment></xbrli:entity><xbrli:period><xbrli:instant>2026-09-26</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:context id="c-4"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier></xbrli:entity>
<xbrli:period><xbrli:instant>2026-09-26</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
</ix:header>"""

FILING = HEADER + """
<p>Net sales grew to <ix:nonFraction name="us-gaap:Revenues" contextRef="c-1" unitRef="usd" decimals="-6" scale="6">478,834</ix:nonFraction> in the year.</p>
<table>
<tr><td>Total net sales</td><td>$</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c-1" unitRef="usd" decimals="-6" scale="6">478,834</ix:nonFraction></td></tr>
<tr><td><span>iPhone</span></td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c-2" unitRef="usd" decimals="-6" scale="6">254,098</ix:nonFraction></td></tr>
<tr><td>Remaining performance obligation, next 12 months</td><td><ix:nonFraction name="us-gaap:RevenueRemainingPerformanceObligation" contextRef="c-3" unitRef="usd" decimals="-6" scale="6">9,000</ix:nonFraction></td></tr>
<tr><td>Other income/(expense), net</td><td>(<ix:nonFraction name="us-gaap:NonoperatingIncomeExpense" contextRef="c-1" unitRef="usd" decimals="-6" scale="6" sign="-">1,174</ix:nonFraction>)</td></tr>
<tr><td>Repurchases</td><td><ix:nonFraction name="us-gaap:Repurchases" contextRef="c-1" unitRef="usd" scale="6" format="ixt:fixed-zero">&#8212;</ix:nonFraction></td></tr>
<tr><td>Shares outstanding</td><td><ix:nonFraction name="us-gaap:SharesOutstanding" contextRef="c-4" unitRef="shares" scale="3" decimals="-3">14,594,180</ix:nonFraction></td></tr>
<tr><td>Empty</td><td><ix:nonFraction name="us-gaap:Nothing" contextRef="c-1" unitRef="usd" xsi:nil="true"/></td></tr>
</table>
<p><ix:nonFraction name="us-gaap:Bad" contextRef="c-9" unitRef="usd">1</ix:nonFraction> and
<ix:nonFraction name="us-gaap:Words" contextRef="c-1" unitRef="usd" format="ixt-sec:numwordsen">many</ix:nonFraction>.</p>
"""


def extracted():
    found, skipped = xbrl.extract(FILING)
    return {(f.concept, f.dimensions, f.value): f for f in found}, found, skipped


# --- Reading the filing ------------------------------------------------------------------------------------

def test_a_fact_has_its_exact_value_period_unit_and_label():
    by, _, _ = extracted()
    sales = by[("us-gaap:Revenues", "", 478834e6)]
    assert (sales.start, sales.end, sales.duration, sales.unit, sales.decimals) == \
        (date(2025, 9, 28), date(2026, 9, 26), "FY", "USD", -6)
    assert by[("us-gaap:Revenues", "ProductOrServiceAxis=IPhoneMember", 254098e6)].label == "iPhone"


def test_the_table_copy_is_kept_when_the_prose_tagged_the_figure_first():
    by, found, _ = extracted()
    sales = by[("us-gaap:Revenues", "", 478834e6)]
    assert sales.in_table and sales.label == "Total net sales"
    assert sum(f.concept == "us-gaap:Revenues" and not f.dimensions for f in found) == 1


def test_a_typed_dimension_is_kept_so_part_of_a_total_is_not_the_total():
    by, _, _ = extracted()
    [rpo] = [f for f in by.values() if f.concept == "us-gaap:RevenueRemainingPerformanceObligation"]
    assert rpo.dimensions == "RevenueRemainingPerformanceObligationExpectedTimingOfSatisfactionStartDateAxis=2026-09-27"


def test_signs_dashes_scale_and_points_in_time_are_read():
    by, _, _ = extracted()
    assert ("us-gaap:NonoperatingIncomeExpense", "", -1174e6) in by
    assert ("us-gaap:Repurchases", "", 0.0) in by
    shares = by[("us-gaap:SharesOutstanding", "", 14594180000.0)]
    assert shares.unit == "shares" and shares.start is None and shares.duration is None


def test_what_cannot_be_read_is_counted():
    _, _, skipped = extracted()
    assert skipped == {"nil": 1, "unreadable": 1, "no context": 1, "no unit": 0}


@pytest.mark.parametrize("days, duration", [(91, "3M"), (182, "6M"), (273, "9M"), (364, "FY"), (371, "FY"), (30, None)])
def test_a_period_is_three_six_nine_or_twelve_months(days, duration):
    start = date(2025, 1, 1)
    assert xbrl.Fact("x", "x", start, start + timedelta(days=days - 1), "USD", 1.0, None, "").duration == duration


# --- Searching them ------------------------------------------------------------------------------------------

def row(i, label, concept, end, duration, value, *, dims="", unit="USD", table=True):
    return (i, "0000320193-26-000026", concept, label, date(2025, 9, 28), end, duration, unit, value, -6, dims, table,
            "AAPL", "10-K", 2026, "FY", date(2026, 9, 26), 0.1)


ROWS = [
    row(1, "Total net sales", "us-gaap:Revenues", date(2026, 9, 26), "FY", 478834e6),
    row(2, "Total net sales", "us-gaap:Revenues", date(2025, 9, 27), "FY", 416161e6),
    row(3, "Portion of total net sales that was included in deferred revenue as of the beginning of the period",
        "us-gaap:ContractWithCustomerLiabilityRevenueRecognized", date(2026, 9, 26), "FY", 8717e6),
    row(4, "iPhone", "us-gaap:Revenues", date(2026, 9, 26), "FY", 254098e6, dims="ProductOrServiceAxis=IPhoneMember"),
    row(5, "Total net sales", "us-gaap:Revenues", date(2026, 6, 27), "3M", 94036e6),
    row(6, "Net income", "us-gaap:NetIncomeLoss", date(2026, 9, 26), "FY", 132175e6),
    row(7, "Greater China", "us-gaap:Revenues", date(2026, 9, 26), "FY", 64000e6,
        dims="StatementBusinessSegmentsAxis=GreaterChinaSegmentMember"),
]


class Conn:
    def __init__(self, rows=ROWS):
        self.rows, self.asked = rows, []

    def execute(self, sql, params=()):
        self.asked.append(params)
        return SimpleNamespace(fetchall=lambda: list(self.rows))


def ids(question, durations, k=3):
    return [h.id for h in facts.search(Conn(), ["a"], question, durations, k)]


def test_the_filings_own_period_then_its_comparative():
    assert ids("Apple's total net sales in fiscal 2026", {"FY"}, 2) == [1, 2]


def test_a_label_of_the_questions_own_words_ranks_first():
    assert ids("Apple net income fiscal 2026", {"FY"}, 1) == [6]
    assert 3 not in ids("Apple's total net sales in fiscal 2026", {"FY"}, 2)


def test_a_segment_counts_only_when_named_and_is_matched_as_written_and_split():
    assert ids("Apple iPhone net sales in fiscal 2026", {"FY"}, 1) == [4]
    assert ids("Apple net sales in Greater China in fiscal 2026", {"FY"}, 1) == [7]
    assert 4 not in ids("Apple net sales in fiscal 2026", {"FY"}, 2)


def test_the_period_asked_about_decides_between_equal_labels():
    assert ids("total net sales for the three months ended June 27, 2026", {"3M"}, 1) == [5]


def test_the_text_search_is_asked_for_content_words_only():
    conn = Conn()
    facts.search(conn, ["a"], "What were Apple's total net sales in fiscal 2026?", {"FY"})
    query = conn.asked[0][0]
    assert query == "net | sales" and "apple" not in query
    assert facts.search(Conn(), [], "net sales") == [] and facts.search(Conn(), ["a"], "what was the?") == []


@pytest.mark.parametrize("question, periods, wanted", [
    ("net sales for the nine months ended June 27", [], {"9M"}), ("the fourth quarter net income", ["Q4"], {"FY", "9M"}),
    ("net sales in the third quarter", ["Q3"], {"3M"}), ("net sales in fiscal 2026", ["FY"], {"FY"}),
    ("net sales", [], set()),
])
def test_which_period_lengths_a_question_wants(question, periods, wanted):
    assert facts.wants_durations(question, periods) == wanted


def test_a_value_is_written_as_a_filing_prints_it():
    assert facts.show_value(478834e6, "USD", -6) == "$478,834 million"
    assert facts.show_value(-57e6, "USD", -6) == "-$57 million"
    assert facts.show_value(8.46, "USD/shares", 2) == "$8.46 per share"
    assert facts.show_value(215e6, "shares", -6) == "215 million shares"
    assert facts.show_value(1234.0, "USD", 0) == "$1,234"


def test_a_change_says_which_way_it_went():
    label = "Net decrease (increase) in operating working capital"
    def change(value, concept="us-gaap:IncreaseDecreaseInOperatingCapital"):
        return facts.FactHit(*row(9, label, concept, date(2026, 9, 26), "9M", value))
    assert change(2218e6).text.endswith("Value: an increase of $2,218 million.")
    assert change(-57e6).text.endswith("Value: a decrease of $57 million.")
    assert change(0.0).text.endswith("Value: $0.")
    assert change(-57e6, "us-gaap:NetIncomeLoss").text.endswith("Value: -$57 million."), "a level keeps its sign"
    [up], [down] = nc.fact_printed(1, change(2218e6).text), nc.fact_printed(1, change(-57e6).text)
    assert (up.value, up.scale, up.direction) == (2218, 1e6, 1) and (down.value, down.direction) == (57, -1)
    assert nc.fact_printed(1, facts.FactHit(*ROWS[0]).text)[0].direction is None


def test_a_fact_reads_as_one_figure_with_its_period_and_cites_like_a_passage():
    hit = facts.FactHit(*ROWS[0])
    assert hit.text == ("XBRL fact from the AAPL 10-K for fiscal 2026 full year: Total net sales. Period: the fiscal "
                        "year ended September 26, 2026. Concept: Revenues. Value: $478,834 million.")
    assert [f.written for f in nc.read_figures(hit.text) if nc.checkable(f)] == ["$478,834 million"]
    assert "Segment: Product Or Service: IPhone." in facts.FactHit(*ROWS[3]).text
    chunk = hit.as_chunk()
    assert (chunk.kind, chunk.start_char, chunk.chunk_id, chunk.label) == \
        ("fact", -1, "fact:1", "XBRL fact, AAPL 10-K fiscal 2026 full year")
    assert Chunk(text="x", source="f.htm", page=3).label == "f.htm p.3"


# --- In the pipeline -----------------------------------------------------------------------------------------

def trace_with_a_passage():
    trace = QueryTrace(query=preprocess("What were Apple's total net sales in fiscal 2026?"))
    trace.retrieved = [(Chunk(text="Net sales rose.", source="aapl.htm", page=1, chunk_id="p1"), 0.9)]
    return trace


@pytest.mark.facts_on
def test_the_facts_follow_the_passages_once_each():
    trace, conn = trace_with_a_passage(), Conn()
    search = [(Filters(accessions=("0000320193-26-000026",)), "Apple total net sales fiscal 2026", ["FY"], 2)]
    query_processor._add_facts(trace, SimpleNamespace(conn=conn), search)
    query_processor._add_facts(trace, SimpleNamespace(conn=conn), search)
    assert [c.kind for c, _ in trace.retrieved] == ["text", "fact", "fact"] and "facts" in trace.timings


@pytest.mark.facts_on
@pytest.mark.sorter_on
def test_the_steps_take_turns_when_the_sorter_chooses(monkeypatch):
    trace = trace_with_a_passage()
    hit = lambda n: SimpleNamespace(id=n, score=1.0, as_chunk=lambda: SimpleNamespace(chunk_id=f"fact:{n}"))
    lists = [[hit(1), hit(2), hit(3)], [hit(4), hit(1)]]
    monkeypatch.setattr(query_processor.facts, "search", lambda *a: lists.pop(0))
    here = Filters(accessions=("a",))
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(here, "the year", ["FY"], 5), (here, "nine months", ["Q3"], 5)])
    assert [c.chunk_id for c, _ in trace.retrieved[1:]] == ["fact:1", "fact:4", "fact:2", "fact:3"]


@pytest.mark.facts_on
def test_no_facts_without_a_filing_a_database_or_the_setting(monkeypatch):
    trace = trace_with_a_passage()
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(None, "net sales", ["FY"], 5)])
    query_processor._add_facts(trace, SimpleNamespace(), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    monkeypatch.setattr(config, "FACTS", False)
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    assert len(trace.retrieved) == 1


@pytest.mark.facts_on
def test_a_failed_lookup_does_not_sink_the_question():
    class Broken:
        def execute(self, *a, **k):
            raise RuntimeError("connection lost")

    trace = trace_with_a_passage()
    query_processor._add_facts(trace, SimpleNamespace(conn=Broken()), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    assert len(trace.retrieved) == 1 and trace.notes == ["the XBRL facts could not be looked up"]


@pytest.mark.facts_on
def test_a_lookup_that_fails_halfway_keeps_what_was_found(monkeypatch):
    def search(*a):
        if asked:
            raise RuntimeError("connection lost")
        asked.append(a)
        return [SimpleNamespace(id=1, score=1.0, as_chunk=lambda: SimpleNamespace(chunk_id="fact:1"))]

    trace, asked, here = trace_with_a_passage(), [], Filters(accessions=("a",))
    monkeypatch.setattr(query_processor.facts, "search", search)
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(here, "the year", ["FY"], 5), (here, "nine months", ["Q3"], 5)])
    assert [c.chunk_id for c, _ in trace.retrieved[1:]] == ["fact:1"] and trace.notes == ["the XBRL facts could not be looked up"]


def test_the_answer_and_the_figure_reader_know_what_a_fact_is():
    from utils import prompts

    assert "Some excerpts are XBRL facts" in prompts.RAG_SYSTEM and "another period or segment" in prompts.RAG_SYSTEM
    assert "XBRL fact" in prompts.FIGURES_SYSTEM


def test_the_fingerprint_names_what_the_facts_table_holds(monkeypatch):
    from evaluation import answers

    class FactsConn:
        state = (184939, 200000)

        def execute(self, sql, params=()):
            return SimpleNamespace(fetchone=lambda: self.state)

    conn = FactsConn()
    store = SimpleNamespace(conn=conn, scope=Filters(kinds=("text",)))
    monkeypatch.setattr(answers, "keyword_fingerprint", lambda *a, **k: {"scope": "s", "count": 1, "max_id": 1, "words": 1})
    monkeypatch.setattr(answers, "where", lambda scope: ("", []))
    monkeypatch.setattr(answers, "keyword_engine", lambda s: "lakebase")
    monkeypatch.setattr(config, "FACTS", True)
    before = answers.fingerprint(store, {"version": 1})
    conn.state = (184950, 400000)                       # the facts read again
    assert answers.fingerprint(store, {"version": 1}) != before
    monkeypatch.setattr(config, "FACTS", False)
    assert answers.fingerprint(store, {"version": 1}) != before
