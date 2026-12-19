"""XBRL facts (NEO P6, built in 7.3): read from the filings, searched per question, given to the answer.

The extractor and the search are tested on made-up markup and rows, with no database; the migration and
the ingest are covered with the other database tests (`test_db_schema`, `test_db_ingest`).
"""

from __future__ import annotations

from datetime import date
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

FILING = """
<ix:header><xbrli:context id="c-1"><xbrli:entity><xbrli:identifier scheme="s">0000320193</xbrli:identifier></xbrli:entity>
<xbrli:period><xbrli:startDate>2025-09-28</xbrli:startDate><xbrli:endDate>2026-09-26</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c-2"><xbrli:entity><xbrli:identifier scheme="s">0000320193</xbrli:identifier>
<xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">aapl:IPhoneMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
<xbrli:period><xbrli:startDate>2025-09-28</xbrli:startDate><xbrli:endDate>2026-09-26</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c-3"><xbrli:entity><xbrli:identifier scheme="s">0000320193</xbrli:identifier></xbrli:entity>
<xbrli:period><xbrli:startDate>2026-03-29</xbrli:startDate><xbrli:endDate>2026-06-27</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="c-4"><xbrli:entity><xbrli:identifier scheme="s">0000320193</xbrli:identifier></xbrli:entity>
<xbrli:period><xbrli:instant>2026-09-26</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
<xbrli:unit id="usdPerShare"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>
<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide></xbrli:unit></ix:header>
<table>
<tr><td>Total net sales</td><td>$</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c-1" unitRef="usd" decimals="-6" scale="6" format="ixt:num-dot-decimal" id="f1">478,834</ix:nonFraction></td></tr>
<tr><td><span>iPhone</span></td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c-2" unitRef="usd" decimals="-6" scale="6" id="f2">254,098</ix:nonFraction></td></tr>
<tr><td>Quarterly net sales</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c-3" unitRef="usd" decimals="-6" scale="6">94,036</ix:nonFraction></td></tr>
<tr><td>Other income/(expense), net</td><td>(<ix:nonFraction name="us-gaap:NonoperatingIncomeExpense" contextRef="c-1" unitRef="usd" decimals="-6" scale="6" sign="-">1,174</ix:nonFraction>)</td></tr>
<tr><td>Repurchases</td><td><ix:nonFraction name="us-gaap:Repurchases" contextRef="c-1" unitRef="usd" scale="6" format="ixt:fixed-zero">&#8212;</ix:nonFraction></td></tr>
<tr><td>Diluted</td><td><ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="c-1" unitRef="usdPerShare" decimals="2">8.46</ix:nonFraction></td></tr>
<tr><td>Shares outstanding</td><td><ix:nonFraction name="us-gaap:SharesOutstanding" contextRef="c-4" unitRef="shares" scale="3" decimals="-3">14,594,180</ix:nonFraction></td></tr>
</table>
<p>Net sales were <ix:nonFraction name="us-gaap:Revenues" contextRef="c-1" unitRef="usd" decimals="-6" scale="6">478,834</ix:nonFraction> again,
and <ix:nonFraction name="us-gaap:Bad" contextRef="c-9" unitRef="usd">1</ix:nonFraction> has no context and
<ix:nonFraction name="us-gaap:Words" contextRef="c-1" unitRef="usd" format="ixt-sec:numwordsen">many</ix:nonFraction> is no number.</p>
"""


# --- Reading the filing --------------------------------------------------------------------------

def extracted():
    found, skipped = xbrl.extract(FILING)
    return {(f.concept, f.dimensions, f.end, f.value): f for f in found}, found, skipped


def test_a_fact_has_its_exact_value_period_unit_and_segment():
    by, found, _ = extracted()
    sales = by[("us-gaap:Revenues", "", date(2026, 9, 26), 478834e6)]
    assert (sales.start, sales.duration, sales.unit, sales.decimals) == (date(2025, 9, 28), "FY", "USD", -6)
    assert sales.label == "Total net sales" and sales.in_table
    iphone = by[("us-gaap:Revenues", "ProductOrServiceAxis=IPhoneMember", date(2026, 9, 26), 254098e6)]
    assert iphone.label == "iPhone"
    assert by[("us-gaap:Revenues", "", date(2026, 6, 27), 94036e6)].duration == "3M"


def test_signs_zero_dashes_per_share_units_and_scale_are_read():
    by, _, _ = extracted()
    assert by[("us-gaap:NonoperatingIncomeExpense", "", date(2026, 9, 26), -1174e6)].label.startswith("Other income")
    assert by[("us-gaap:Repurchases", "", date(2026, 9, 26), 0.0)].value == 0.0
    eps = by[("us-gaap:EarningsPerShareDiluted", "", date(2026, 9, 26), 8.46)]
    assert eps.unit == "USD/shares"
    shares = by[("us-gaap:SharesOutstanding", "", date(2026, 9, 26), 14594180000.0)]
    assert shares.unit == "shares" and shares.start is None and shares.duration is None


def test_a_fact_is_kept_once_and_what_cannot_be_read_is_counted():
    _, found, skipped = extracted()
    assert sum(f.concept == "us-gaap:Revenues" and f.value == 478834e6 and not f.dimensions for f in found) == 1
    assert skipped == {"unreadable": 1, "no context": 1, "no unit": 0}
    prose = next(f for f in found if f.concept == "us-gaap:Revenues" and f.value == 478834e6)
    assert prose.in_table, "the table's own copy is the one kept, with its row label"


def test_a_fact_outside_a_table_is_named_by_its_concept():
    found, _ = xbrl.extract(FILING.replace("<table>", "<div>").replace("</table>", "</div>").replace("<tr>", "<p>")
                            .replace("</tr>", "</p>"))
    assert all(not f.in_table for f in found)
    assert xbrl.concept_words("us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax") == \
        "Revenue From Contract With Customer Excluding Assessed Tax"


@pytest.mark.parametrize("days, duration", [(91, "3M"), (182, "6M"), (273, "9M"), (364, "FY"), (371, "FY"), (30, None)])
def test_a_period_is_three_six_nine_or_twelve_months(days, duration):
    from datetime import timedelta
    start = date(2025, 1, 1)
    fact = xbrl.Fact("x", "x", start, start + timedelta(days=days - 1), "USD", 1.0, None, "")
    assert fact.duration == duration


# --- Searching them ------------------------------------------------------------------------------

def row(i, label, concept, end, duration, value, *, dims="", decimals=-6, unit="USD", table=True, filing_end=date(2026, 9, 26)):
    return (i, "0000320193-26-000026", concept, label, date(2025, 9, 28), end, duration, unit, value, decimals,
            dims, table, "AAPL", "10-K", 2026, "FY", filing_end)


ROWS = [
    row(1, "Total net sales", "us-gaap:Revenues", date(2026, 9, 26), "FY", 478834e6),
    row(2, "Total net sales", "us-gaap:Revenues", date(2025, 9, 27), "FY", 416161e6),
    row(3, "Portion of total net sales that was included in deferred revenue as of the beginning of the period",
        "us-gaap:ContractWithCustomerLiabilityRevenueRecognized", date(2026, 9, 26), "FY", 8717e6),
    row(4, "iPhone", "us-gaap:Revenues", date(2026, 9, 26), "FY", 254098e6, dims="ProductOrServiceAxis=IPhoneMember"),
    row(5, "Total net sales", "us-gaap:Revenues", date(2026, 6, 27), "3M", 94036e6),
    row(6, "Net income", "us-gaap:NetIncomeLoss", date(2026, 9, 26), "FY", 132175e6),
]


class Conn:
    def __init__(self, rows=ROWS):
        self.rows, self.asked = rows, []

    def execute(self, sql, params=()):
        self.asked.append(params)
        return SimpleNamespace(fetchall=lambda: list(self.rows))


def test_the_facts_are_ranked_by_how_much_of_the_question_they_cover():
    hits = facts.search(Conn(), ["0000320193-26-000026"], "Apple's total net sales in fiscal 2026", {"FY"}, 4)
    assert [h.id for h in hits][:2] == [1, 2], "the filing's own period, then its comparative"
    assert hits[0].shown == "$478,834 million"
    assert 3 not in [h.id for h in hits][:2], "a label that is mostly other words ranks below a label that is the question's"


def test_a_segment_is_a_hit_only_when_the_question_names_it():
    named = facts.search(Conn(), ["a"], "Apple iPhone net sales in fiscal 2026", {"FY"}, 3)
    assert named[0].id == 4 and named[0].segment == "Product Or Service: IPhone"
    plain = facts.search(Conn(), ["a"], "Apple net sales in fiscal 2026", {"FY"}, 3)
    assert plain[0].id == 1 and plain[-1].id != 4 or 4 not in [h.id for h in plain][:1]


def test_the_period_asked_about_decides_between_equal_labels():
    quarter = facts.search(Conn(), ["a"], "total net sales for the three months ended June 27, 2026", {"3M"}, 3)
    assert quarter[0].id == 5
    year = facts.search(Conn(), ["a"], "total net sales", {"FY"}, 3)
    assert year[0].id == 1


def test_no_filing_or_no_words_finds_nothing_and_asks_nothing():
    conn = Conn()
    assert facts.search(conn, [], "net sales", {"FY"}) == [] and facts.search(conn, ["a"], "what was the?", None) == []
    assert conn.asked == []


@pytest.mark.parametrize("question, periods, wanted", [
    ("net sales for the nine months ended June 27", [], {"9M"}),
    ("the fourth quarter net income", ["Q4"], {"FY", "9M"}),
    ("net sales in the third quarter", ["Q3"], {"3M"}),
    ("net sales in fiscal 2026", ["FY"], {"FY"}),
    ("net sales", [], set()),
])
def test_which_period_lengths_a_question_wants(question, periods, wanted):
    assert facts.wants_durations(question, periods) == wanted


def test_a_word_is_read_as_written_so_iphone_is_one_word():
    assert facts.tokens("Apple iPhone net sales") == {"iphone", "net", "sales"}
    assert facts.tokens("RevenueFromContractWithCustomer", camel=True) >= {"revenu", "custom"}


def test_a_value_is_shown_as_the_filing_prints_it():
    assert facts.show_value(478834e6, "USD", -6) == "$478,834 million"
    assert facts.show_value(94.2e9, "USD", -8) == "$94.2 billion" or facts.show_value(94.2e9, "USD", -8).startswith("$94,")
    assert facts.show_value(8.46, "USD/shares", 2) == "$8.46 per share"
    assert facts.show_value(215e6, "shares", -6) == "215 million shares"
    assert facts.show_value(53388e3, "shares", -3) == "53,388 thousand shares"
    assert facts.show_value(1234.0, "USD", 0) == "$1,234"


def test_a_fact_reads_as_a_sentence_with_one_figure_and_no_stray_numbers():
    hit = facts.FactHit(*ROWS[0])
    text = hit.text
    assert text.startswith("XBRL fact from the AAPL 10-K for fiscal 2026 full year. Total net sales, the fiscal year ended "
                           "September 26, 2026.") and text.endswith("Value: $478,834 million.")
    assert [f.written for f in nc.parse_figures(text)] == ["$478,834 million"]       # dates are words, not figures
    iphone = facts.FactHit(*ROWS[3]).text
    assert "Segment: Product Or Service: IPhone." in iphone


def test_a_fact_is_a_passage_that_can_be_cited_and_is_never_located_in_the_filing():
    chunk = facts.FactHit(*ROWS[0]).as_chunk()
    assert (chunk.kind, chunk.start_char, chunk.end_char, chunk.chunk_id) == ("fact", -1, -1, "fact:1")
    assert chunk.label == "XBRL fact, AAPL 10-K fiscal 2026 full year" and "p." not in chunk.label
    assert Chunk(text="x", source="f.htm", page=3).label == "f.htm p.3"


def test_the_verifier_reads_a_fact_like_any_excerpt():
    from schemas import Answer

    fact = facts.FactHit(*ROWS[0]).as_chunk()
    excerpt = nc.Excerpt(1, fact.text)
    claim = Answer.model_validate({"claims": [{"text": "Apple's total net sales were $478,834 million in fiscal 2026.",
                                               "citations": [1]}], "declined": False, "decline_reason": None})
    assert nc.check_answer(claim, [excerpt])[0].verdict == "supported"
    wrong = Answer.model_validate({"claims": [{"text": "Apple's total net sales were $416,161 million in fiscal 2026.",
                                               "citations": [1]}], "declined": False, "decline_reason": None})
    assert nc.check_answer(wrong, [excerpt])[0].verdict == "unsupported"


# --- In the pipeline ----------------------------------------------------------------------------------------

def trace_with_passages():
    trace = QueryTrace(query=preprocess("What were Apple's total net sales in fiscal 2026?"))
    trace.retrieved = [(Chunk(text="Net sales rose.", source="aapl.htm", page=1, chunk_id="p1"), 0.9)]
    return trace


@pytest.mark.facts_on
def test_the_facts_follow_the_passages_in_the_excerpts(monkeypatch):
    trace, conn = trace_with_passages(), Conn()
    query_processor._add_facts(trace, SimpleNamespace(conn=conn),
                               [(Filters(accessions=("0000320193-26-000026",)), "Apple total net sales fiscal 2026",
                                 ["FY"], 2)])
    assert [c.kind for c, _ in trace.retrieved] == ["text", "fact", "fact"]
    assert [h.id for h in trace.fact_hits] == [1, 2] and "facts" in trace.timings
    # a second search over the same filing does not add the same fact twice
    query_processor._add_facts(trace, SimpleNamespace(conn=conn),
                               [(Filters(accessions=("0000320193-26-000026",)), "Apple total net sales fiscal 2026",
                                 ["FY"], 2)])
    assert len(trace.fact_hits) == 2


@pytest.mark.facts_on
def test_nothing_is_added_without_a_filing_a_database_or_the_setting(monkeypatch):
    trace = trace_with_passages()
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(None, "net sales", ["FY"], 5)])
    query_processor._add_facts(trace, SimpleNamespace(), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    monkeypatch.setattr(config, "FACTS", False)
    query_processor._add_facts(trace, SimpleNamespace(conn=Conn()), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    assert len(trace.retrieved) == 1 and trace.fact_hits == []


@pytest.mark.facts_on
def test_a_failed_lookup_does_not_sink_the_question():
    class Broken:
        def execute(self, *a, **k):
            raise RuntimeError("connection lost")

    trace = trace_with_passages()
    query_processor._add_facts(trace, SimpleNamespace(conn=Broken()), [(Filters(accessions=("a",)), "net sales", ["FY"], 5)])
    assert len(trace.retrieved) == 1 and trace.notes == ["the XBRL facts could not be looked up"]


def test_the_answer_prompt_and_the_figure_reader_know_what_a_fact_is():
    from utils import prompts

    assert "XBRL fact" in prompts.RAG_SYSTEM and "another period or segment" in prompts.RAG_SYSTEM
    assert "XBRL fact" in prompts.FIGURES_SYSTEM


def test_the_facts_are_in_the_answer_fingerprint_only_when_on(monkeypatch):
    from evaluation import answers

    store = SimpleNamespace(conn=None, scope=Filters(kinds=("text",)))
    monkeypatch.setattr(answers, "keyword_fingerprint", lambda *a, **k: {"scope": "s", "count": 1, "max_id": 1, "words": 1})
    monkeypatch.setattr(answers, "where", lambda scope: ("", []))
    monkeypatch.setattr(answers, "keyword_engine", lambda s: "lakebase")
    snapshot = {"version": 1}
    monkeypatch.setattr(config, "FACTS", False)
    off = answers.fingerprint(store, snapshot)
    monkeypatch.setattr(config, "FACTS", True)
    on = answers.fingerprint(store, snapshot)
    monkeypatch.setattr(config, "FACT_K", config.FACT_K + 1)
    assert on != off and answers.fingerprint(store, snapshot) != on
