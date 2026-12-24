"""The split route (ROADMAP 6.1): sub-questions, each in its own filing, and the calculator.

The row is `evaluation/results/split_route.json`:
`python -m evaluation.evaluate --name "Split route (6.1)" --out split_route --answer-host bedrock ...`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from backend import calculator, decompose, router
from backend.filters import FacetFilter
from backend.intent_classifier import DOCUMENT_QUERY, SUMMARIZATION, Intent
from backend.providers.base import OutOfTokens, Provider
from backend.query_processor import answer_now, process
from db.store import Filters
from ingestion.chunker import Chunk
from schemas import Answer, AskedPeriod, Decomposition, QueryFacets, StepFigure, StepFigures
from utils import config

pytestmark = pytest.mark.roadmap("6.1")
RESULTS = config.PROJECT_ROOT / "evaluation" / "results"


# --- The calculator ------------------------------------------------------------------------

def test_q4_is_the_year_less_nine_months_in_the_first_figures_scale():
    assert calculator.work_out("q4", (478834, "USD", "millions"), (364357, "USD", "millions")) == \
        (114477, "USD", "millions")
    # Chevron, 5.5's critical case: worked out here, never by the model.
    assert calculator.work_out("q4", (12299, "USD", "millions"), (9529, "USD", "millions"))[0] == 2770
    value, unit, scale = calculator.work_out("q4", (94.193, "USD", "billions"), (69629, "USD", "millions"))
    assert (round(value, 3), unit, scale) == (24.564, "USD", "billions")


def test_a_change_from_a_rounded_figure_is_no_more_precise_than_it():
    # Chevron's Q4: nine months read as "$9.5 billion" beside a year of "12,299 million" (right: 2,770).
    value, _, scale = calculator.work_out("q4", (12299, "USD", "millions"), (9.5, "USD", "billions"))
    assert (value, scale) == (2800, "millions")
    assert calculator.work_out("difference", (94.2, "USD", "billions"), (69629, "USD", "millions"))[0] == \
        pytest.approx(24.6)
    # Figures in one scale are left as they are: 4.9 is 4.90, not a rounded figure.
    assert calculator.work_out("difference", (6.57, "USD", "units"), (4.9, "USD", "units"))[0] == pytest.approx(1.67)


def test_a_round_figure_keeps_the_decimals_the_filing_prints():
    # "$94.0 billion" arrives as the number 94: without its decimal the result was "24 billion".
    year, nine = (94.0, "USD", "billions"), (69629, "USD", "millions")
    assert calculator.work_out("q4", year, nine, places=(1, 0))[0] == pytest.approx(24.4)
    assert calculator.work_out("q4", (94.2, "USD", "billions"), (69.629, "USD", "billions"),
                               places=(1, 3))[0] == pytest.approx(24.6), "one scale, but not one precision"
    assert calculator.work_out("difference", (6.57, "USD", "units"), (4.9, "USD", "units"),
                               places=(2, 1))[0] == pytest.approx(1.67), "amounts per share are left alone"


@pytest.mark.parametrize("operation", ["difference", "growth"])
def test_a_change_lost_in_the_rounding_is_not_given_as_none(operation):
    with pytest.raises(calculator.CannotWorkOut, match="rounded too far"):
        calculator.work_out(operation, (1.2, "USD", "billions"), (1180, "USD", "millions"))
    assert calculator.work_out(operation, (1200, "USD", "millions"), (1200, "USD", "millions"))[0] == 0, "no change"


def test_difference_growth_and_share():
    assert calculator.work_out("difference", (713163, "USD", "millions"), (680985, "USD", "millions"))[0] == 32178
    growth, unit, _ = calculator.work_out("growth", (713163, "USD", "millions"), (680985, "USD", "millions"))
    assert unit == "percent" and round(growth, 1) == 4.7
    fall, _, _ = calculator.work_out("growth", (6078, "USD", "millions"), (10361, "USD", "millions"))
    assert round(fall, 1) == -41.3
    share, _, _ = calculator.work_out("share", (45, "USD", "millions"), (0.2, "USD", "billions"))
    assert share == pytest.approx(22.5)


def test_what_the_calculator_will_not_work_out():
    with pytest.raises(calculator.CannotWorkOut, match="different units"):
        calculator.work_out("q4", (79.6, "shares", "millions"), (25.8, "USD", "billions"))
    with pytest.raises(calculator.CannotWorkOut, match="division by zero"):
        calculator.work_out("growth", (5, "USD", "millions"), (0, "USD", "millions"))
    with pytest.raises(calculator.CannotWorkOut, match="unknown operation"):
        calculator.work_out("average", (5, "USD", "units"), (3, "USD", "units"))


def test_results_are_written_as_a_reader_would():
    assert calculator.written(114477, "USD", "millions") == "114,477 million USD"
    assert calculator.written(4.7254, "percent", "units") == "4.7%"
    assert calculator.written(-1.5, "USD", "billions") == "-1.5 billion USD"


# --- The schemas ---------------------------------------------------------------------------

def step(question="q", ticker="AAPL", year=2026, period="FY"):
    return {"question": question, "ticker": ticker, "fiscal_year": year, "fiscal_period": period}


def test_the_plan_keeps_to_the_step_limit_and_real_steps():
    ok = Decomposition.parse(json.dumps({"steps": [step(), step(period="Q3")],
                                         "calculations": [{"operation": "q4", "inputs": [1, 2], "label": "Q4"}]}))
    assert len(ok.steps) == 2
    too_many = {"steps": [step()] * (config.DECOMPOSE_MAX_STEPS + 1), "calculations": []}
    with pytest.raises(ValidationError, match="at most"):
        Decomposition.parse(json.dumps(too_many))
    with pytest.raises(ValidationError, match="step numbers"):
        Decomposition.parse(json.dumps({"steps": [step()], "calculations": [
            {"operation": "growth", "inputs": [1, 3], "label": "x"}]}))
    with pytest.raises(ValidationError, match="two different steps"):
        Decomposition.parse(json.dumps({"steps": [step(), step()], "calculations": [
            {"operation": "growth", "inputs": [1, 1], "label": "x"}]}))
    with pytest.raises(ValidationError):
        Decomposition.parse(json.dumps({"steps": [step(period="Q4")], "calculations": []})), "no filing is Q4"


def test_a_figure_names_its_unit_scale_and_excerpt():
    assert StepFigure.parse(json.dumps({"step": 1, "value": None, "unit": None, "scale": None, "citations": []}))
    with pytest.raises(ValidationError, match="unit, its scale"):
        StepFigure.parse(json.dumps({"step": 1, "value": 5.0, "unit": "USD", "scale": "millions", "citations": []}))


# --- Which questions are split -------------------------------------------------------------

def facets(*periods):
    return QueryFacets(periods=[AskedPeriod(ticker=t, fiscal_year=y, fiscal_period=p) for t, y, p in periods],
                       metric=None)


def intent(name=DOCUMENT_QUERY):
    return Intent(name, True, "rule", "test")


def test_q4_comparisons_and_summaries_are_split_and_nothing_else():
    assert "fourth quarter" in decompose.wanted(intent(), facets(("AAPL", 2026, "Q4")))
    assert "compares" in decompose.wanted(intent(), facets(("JPM", 2024, "FY"), ("JPM", 2025, "FY")))
    assert "compares" in decompose.wanted(intent(), facets(("MSFT", 2026, "Q1"), ("MSFT", 2026, "Q3")))
    assert decompose.wanted(intent(), facets(("AAPL", 2026, "FY"))) is None
    assert decompose.wanted(intent(), facets(("AAPL", None, None), ("MSFT", None, None))) is None, \
        "two companies with no period is one search, as before"
    assert decompose.wanted(intent(), None) is None
    assert "summary" in decompose.wanted(intent(SUMMARIZATION), facets(("CVX", 2025, "FY")))


def test_summaries_stay_whole_when_switched_off(monkeypatch):
    monkeypatch.setattr(config, "DECOMPOSE_SUMMARIES", False)
    assert decompose.wanted(intent(SUMMARIZATION), facets(("CVX", 2025, "FY"))) is None


# --- Searching each step in its own filing ---------------------------------------------------

FILINGS = [("a-fy26", "AAPL", "10-K", 2026, "FY"), ("a-q3-26", "AAPL", "10-Q", 2026, "Q3"),
           ("a-q1-26", "AAPL", "10-Q", 2026, "Q1"), ("m-fy26", "MSFT", "10-K", 2026, "FY")]


def chunk(accession: str, n: int, text: str = "") -> Chunk:
    return Chunk(text=text or f"{accession} passage {n}", source=f"{accession}", page=1,
                 chunk_id=f"{accession}-{n}", accession=accession)


class FilingStore:
    """Three passages per filing; a search returns the filings in its filter, and is recorded."""

    narrowed = False

    def __init__(self, texts: dict[str, str] | None = None):
        texts = texts or {}
        self.by_filing = {f[0]: [chunk(f[0], n, texts.get(f"{f[0]}-{n}", "")) for n in range(3)] for f in FILINGS}
        self.asked: list[tuple[str, tuple | None]] = []

    def __len__(self):
        return 12

    sources = ["AAPL", "MSFT"]
    total_words = 100

    def filings(self):
        return FILINGS

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append((query, filters.accessions if filters else None))
        wanted = filters.accessions if filters else list(self.by_filing)
        return [(c, 0.9) for a in wanted for c in self.by_filing[a]][:k]


@pytest.fixture
def plain_search(monkeypatch):
    """No embedding model and no reranker: the fake store decides what comes back."""
    monkeypatch.setattr(config, "RERANKER", None)
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.ones((len(batch), 3), dtype="float32"))


def test_each_step_searches_only_its_own_filing(plain_search):
    store = FilingStore()
    plan = Decomposition.parse(json.dumps({"steps": [step("year"), step("nine months", period="Q3"),
                                                     step("no period", ticker=None, year=None, period=None)],
                                           "calculations": []}))
    split = decompose.Split("test", plan=plan, reason=decompose.PLANNED)
    fallback = FacetFilter(Filters(accessions=("a-fy26", "a-q3-26")), "the question's own")
    merged = decompose.search_steps(split, store, fallback, k=6)
    assert [s.accessions for s in split.steps] == [["a-fy26"], ["a-q3-26"], ["a-fy26", "a-q3-26"]]
    assert store.asked[0] == ("year", ("a-fy26",)) and store.asked[1] == ("nine months", ("a-q3-26",))
    # Interleaved: each step's best first, each chunk once.
    assert [c.chunk_id for c, _ in merged] == ["a-fy26-0", "a-q3-26-0", "a-fy26-1", "a-q3-26-1",
                                               "a-fy26-2", "a-q3-26-2"]


def test_a_step_naming_a_filing_the_store_lacks_uses_the_questions_filter():
    fallback = FacetFilter(None, "the question names no company or period")
    sub = Decomposition.parse(json.dumps({"steps": [step(year=2019)], "calculations": []})).steps[0]
    assert decompose.step_filter(sub, FilingStore(), fallback) is fallback


def test_an_earlier_period_is_searched_in_the_newer_filing_that_prints_it():
    plan = Decomposition.parse(json.dumps({"steps": [
        step("2024", ticker="JPM", year=2024), step("2025", ticker="JPM", year=2025),
        step("2022", ticker="JPM", year=2022),     # three years before 2025: the 2024 10-K prints it
        step("Q3 2025", ticker="JNJ", year=2025, period="Q3")], "calculations": []}))
    years = [s.fiscal_year for s in decompose.comparatives(plan.steps)]
    assert years == [2025, 2025, 2024, 2025]
    quarters = Decomposition.parse(json.dumps({"steps": [
        step("Q3 2025", ticker="JNJ", year=2025, period="Q3"), step("Q3 2024", ticker="JNJ", year=2024, period="Q3"),
        step("Q1 2025", ticker="JNJ", year=2025, period="Q1")], "calculations": []}))
    assert [s.fiscal_year for s in decompose.comparatives(quarters.steps)] == [2025, 2025, 2025], \
        "a quarter a year earlier is in the newer 10-Q; another quarter keeps its own"
    assert [s.question for s in decompose.comparatives(quarters.steps)] == ["Q3 2025", "Q3 2024", "Q1 2025"]


def test_merge_orders_every_steps_passages_by_the_rerankers_score():
    a = [(chunk("x", 0), 5.0), (chunk("x", 1), 1.0)]
    b = [(chunk("y", 0), 3.0), (chunk("x", 1), 4.0), (chunk("y", 1), -2.0)]
    assert [(c.chunk_id, s) for c, s in decompose.merge([a, b], 3)] == [("x-0", 5.0), ("x-1", 4.0), ("y-0", 3.0)]


def test_interleave_gives_each_list_an_equal_share():
    a = [(chunk("x", n), 1.0) for n in range(5)]
    b = [(chunk("y", n), 1.0) for n in range(2)]
    assert [c.chunk_id for c, _ in decompose.interleave([a, b], 5)] == ["x-0", "y-0", "x-1", "y-1", "x-2"]
    assert [c.chunk_id for c, _ in decompose.interleave([a, a], 3)] == ["x-0", "x-1", "x-2"], "each chunk once"


# --- Working out from the figures read -------------------------------------------------------

def q4_split(figures: list[dict]) -> decompose.Split:
    plan = Decomposition.parse(json.dumps({"steps": [step("year"), step("nine months", period="Q3")],
                                           "calculations": [{"operation": "q4", "inputs": [1, 2],
                                                             "label": "Apple Q4 fiscal 2026 net sales"}]}))
    split = decompose.Split("test", plan=plan, reason=decompose.PLANNED)
    split.figures = StepFigures.parse(json.dumps({"figures": figures}))
    return split


def figure(n, value, citations, unit="USD", scale="millions"):
    return {"step": n, "value": value, "unit": unit, "scale": scale, "citations": citations}


def test_the_answer_is_given_the_result_and_the_excerpts_it_came_from():
    split = q4_split([figure(1, 478834, [1]), figure(2, 364357, [4])])
    decompose.work_out(split, sources=6)
    assert split.worked[0].value == 114477
    block = decompose.worked_block(split)
    assert "Apple Q4 fiscal 2026 net sales = 478,834 - 364,357 = 114,477 million USD, from excerpts 1, 4" in block
    assert "do not redo the arithmetic" in block
    assert "- Read: nine months: 364,357 million USD, excerpts 4" in block, "the inputs, stated beside the result"


def test_a_q4_from_the_wrong_column_is_not_worked_out():
    split = q4_split([figure(1, 12299, [1]), figure(2, 3539, [4])])      # Chevron's third quarter, not nine months
    decompose.work_out(split, sources=6)
    assert split.worked[0].line is None and "wrong column" in split.worked[0].missing
    split = q4_split([figure(1, 713.2, [1], scale="billions"), figure(2, 355702, [4])])  # Walmart's six months
    decompose.work_out(split, sources=6)
    assert "wrong column" in split.worked[0].missing
    split = q4_split([figure(1, 12.299, [1], scale="billions"), figure(2, 9529, [4])])
    decompose.work_out(split, sources=6)
    assert split.worked[0].value == pytest.approx(2.77), "scales are reconciled before the check"
    split = q4_split([figure(1, -500, [1]), figure(2, 300, [4])])
    decompose.work_out(split, sources=6)
    assert split.worked[0].value == -800, "a loss is not checked: its shares mean nothing"


def test_a_figure_that_lost_its_scale_is_not_used():
    split = q4_split([figure(1, 94193, [1], scale="units"), figure(2, 69629, [4])])
    decompose.work_out(split, sources=6)
    assert split.worked[0].withheld and "no scale" in split.worked[0].missing
    plan = Decomposition.parse(json.dumps({"steps": [step(), step(year=2025)], "calculations": [
        {"operation": "difference", "inputs": [1, 2], "label": "a"}]}))
    split = decompose.Split("test", plan=plan, reason=decompose.PLANNED)
    split.figures = StepFigures.parse(json.dumps({"figures": [figure(1, 94193, [1], scale="units"),
                                                             figure(2, 88821, [4])]}))
    decompose.work_out(split, sources=6)
    assert all(w.withheld for w in split.worked), "a change too, not only a fourth quarter"


def test_a_figure_no_excerpt_prints_is_not_used():
    # Row 56: the reader gave 12,399 for Chevron's 12,299, and the calculator worked from it.
    texts = ["Net income attributable to Chevron | $12,299 | $17,661"]
    split = q4_split([figure(1, 12399, [1]), figure(2, 9529, [1])])
    decompose.work_out(split, sources=1, texts=[texts[0] + " | 9,529"])
    assert split.worked[0].line is None and "step 1 (12,399)" in split.worked[0].missing
    assert not split.worked[0].withheld, "the answer model may still answer from the excerpts"
    split = q4_split([figure(1, 12299, [1]), figure(2, 9529, [1])])
    decompose.work_out(split, sources=1, texts=[texts[0] + " | 9,529"])
    assert split.worked[0].value == 2770


def test_the_excerpts_say_how_exactly_a_figure_is_printed():
    split = q4_split([figure(1, 94.0, [1], scale="billions"), figure(2, 69629, [2])])
    decompose.work_out(split, sources=2, texts=["Sales were $94.0 billion in 2025.", "Sales | $69,629"])
    assert split.worked[0].line.endswith("= 94 - 69,629 (in billions and millions) = 24.4 billion USD")


def said(*claims, reason=None):
    return Answer(claims=[{"text": c, "citations": [1]} for c in claims], declined=False, decline_reason=reason)


#: What J&J's real excerpts hold besides the figures: a table's "0.0", which $24.571 billion once matched, and
#: other amounts near $24.6 billion.
JNJ_TEXTS = ["Worldwide sales increased 6.0% to $94.2 billion in fiscal 2025.", "Sales to customers | $69,629 | $66,299",
             "Volume | 8.4 | % | 5.9 | % Price | (3.1) | 0.0 Currency | 0.7", "Total debt was $24.6 billion."]


@pytest.mark.parametrize("own", ["$24.571 billion", "approximately $24.6 billion", "$24,571 million"])
def test_the_models_own_fourth_quarter_is_removed_whatever_else_the_excerpts_print(own):
    split = q4_split([figure(1, 94193, [1], scale="units"), figure(2, 69629, [2])])
    decompose.work_out(split, sources=6)
    year, nine = "Sales for fiscal 2025 were $94.2 billion.", "Sales for the first nine months were $69,629 million."
    reply = decompose.without_own_sums(said(year, nine, f"Sales in the fourth quarter were {own}."), split, JNJ_TEXTS)
    assert [c.text for c in reply.claims] == [year, nine]


def test_a_fourth_quarter_the_filing_prints_is_kept():
    split = q4_split([figure(1, 94193, [1], scale="units"), figure(2, 69629, [2])])
    decompose.work_out(split, sources=6)
    printed = said("Sales in the fourth quarter were $24.6 billion.")
    texts = [*JNJ_TEXTS, "Fourth quarter sales were $24,564 million."]
    assert decompose.without_own_sums(printed, split, texts) is printed


def test_removing_a_sum_keeps_the_other_gap_the_model_named():
    split = q4_split([figure(1, 94193, [1], scale="units"), figure(2, 69629, [2])])
    decompose.work_out(split, sources=6)
    claims = ("Sales for fiscal 2025 were $94.2 billion.", "Sales in the fourth quarter were $24.571 billion.")
    other = "The filing does not say sales by country."
    reply = decompose.without_own_sums(said(*claims, reason=other), split, JNJ_TEXTS)
    assert reply.decline_reason.startswith(other) and "could not be worked out" in reply.decline_reason
    same = "The filing does not say Q4 sales; it could not be worked out."
    assert decompose.without_own_sums(said(*claims, reason=same), split, JNJ_TEXTS).decline_reason == same


def test_the_models_own_sum_is_removed_when_the_calculator_withheld_it():
    split = q4_split([figure(1, 94193, [1], scale="units"), figure(2, 69629, [4])])
    decompose.work_out(split, sources=6)
    texts = ["worldwide sales increased 6.0% to $94.2 billion", "Sales to customers | $69,629"]

    own = "Sales in the fourth quarter of fiscal 2025 were $24.571 billion."
    year = "Sales for fiscal 2025 were $94.2 billion."
    reply = decompose.without_own_sums(said(year, own), split, texts)
    assert [c.text for c in reply.claims] == [year]
    assert reply.decline_reason.startswith("The filing does not say") and not reply.declined
    alone = decompose.without_own_sums(said(own), split, texts)
    assert alone.declined and alone.claims == []
    fine = said(year)
    assert decompose.without_own_sums(fine, split, texts) is fine
    worked = q4_split([figure(1, 478834, [1]), figure(2, 364357, [4])])
    decompose.work_out(worked, sources=6)
    any_answer = said(own)
    assert decompose.without_own_sums(any_answer, worked, texts) is any_answer, "only when one was withheld"


def test_a_change_is_worked_out_both_as_an_amount_and_as_a_rate():
    plan = Decomposition.parse(json.dumps({"steps": [step("2026"), step("2025", year=2025)], "calculations": [
        {"operation": "growth", "inputs": [1, 2], "label": "Services growth"}]}))
    split = decompose.Split("test", plan=plan, reason=decompose.PLANNED)
    split.figures = StepFigures.parse(json.dumps({"figures": [figure(1, 123301, [3]), figure(2, 109158, [4])]}))
    decompose.work_out(split, sources=6)
    assert [w.line for w in split.worked] == [
        "Services growth = (123,301 - 109,158) / 109,158 = 13.0%",
        "Services growth (in amount) = 123,301 - 109,158 = 14,143 million USD"]
    both = Decomposition.parse(json.dumps({"steps": [step(), step(year=2025)], "calculations": [
        {"operation": "growth", "inputs": [1, 2], "label": "a"}, {"operation": "difference", "inputs": [1, 2],
                                                                  "label": "b"}]}))
    assert len(decompose.calculations(both)) == 2, "nothing added when the plan has both"


def test_a_figure_not_found_or_miscited_is_not_worked_out():
    split = q4_split([figure(1, 478834, [1]), {"step": 2, "value": None, "unit": None, "scale": None,
                                                "citations": []}])
    decompose.work_out(split, sources=6)
    assert split.worked[0].line is None and "step 2" in split.worked[0].missing
    block = decompose.worked_block(split)
    assert "did not find its figures; answer this part from the excerpts" in block, \
        "a figure not found leaves that part to the usual rules, not to a decline"
    assert not split.worked[0].withheld
    split = q4_split([figure(1, 478834, [1]), figure(2, 364357, [9])])
    decompose.work_out(split, sources=6)
    assert split.worked[0].missing, "a citation past the excerpts given is no citation"
    split = q4_split([figure(1, 79.6, [1], unit="shares"), figure(2, 25.8, [2], scale="billions")])
    decompose.work_out(split, sources=6)
    assert "different units" in split.worked[0].missing and split.worked[0].withheld
    assert "withheld (the figures are in different units" in decompose.worked_block(split)


# --- A figure of the wrong length of time ----------------------------------------------------

def filed(n, value, duration, concept="us-gaap:Revenues", dimensions="ProductOrServiceAxis=GroceryMember", decimals=-6,
          unit="USD"):
    from datetime import date

    from backend.facts import FactHit
    return FactHit(n, "w-q3-26", concept, "Grocery", date(2025, 8, 1), date(2025, 10, 31), duration, unit, value, decimals,
                   dimensions, True, "WMT", "10-Q", 2026, "Q3", date(2025, 10, 31))


def read_as(value, question, scale="millions", hits=()):
    plan = Decomposition.parse(json.dumps({"steps": [step(question, ticker="WMT", period="Q3")], "calculations": []}))
    split = decompose.Split("why", plan=plan)
    split.figures = StepFigures.parse(json.dumps({"figures": [figure(1, value, [2], scale=scale)]}))
    notes = decompose.right_lengths(split, list(hits), [(h.as_chunk(), 1.0) for h in hits])
    got = split.figures.figures[0]
    return got.value, got.scale, got.citations, bool(notes)


def test_a_nine_month_figure_read_for_the_quarter_is_swapped_for_the_filed_one():
    quarter, nine = filed(1, 71_713e6, "3M"), filed(2, 210_636e6, "9M")
    asked = "U.S. grocery sales for the third quarter ended October 31, 2025"
    assert read_as(210636, asked, hits=[quarter, nine]) == (71713, "millions", [1], True)
    assert read_as(210.6, asked, "billions", hits=[quarter, nine]) == (71713, "millions", [1], True), "a rounded one too"
    assert read_as(71713, asked, hits=[quarter, nine]) == (71713, "millions", [2], False), "right already"
    assert read_as(71713, "grocery sales for the nine months ended October 31, 2025",
                   hits=[quarter, nine]) == (210636, "millions", [2], True), "and the other way round"


def test_only_the_same_line_of_the_right_length_is_swapped_in():
    asked = "U.S. grocery sales for the third quarter ended October 31, 2025"
    nine = filed(2, 210_636e6, "9M")
    assert read_as(210636, asked, hits=[nine]) == (210636, "millions", [2], False), "the right one was not given"
    assert read_as(210636, asked, hits=[filed(1, 5e9, "3M", concept="us-gaap:Costs"), nine])[0] == 210636, "another line"
    assert read_as(210636, asked, hits=[filed(1, 5e9, "3M", dimensions=""), nine])[0] == 210636, "another segment"
    assert read_as(123456, asked, hits=[filed(1, 71_713e6, "3M"), nine])[0] == 123456, "a figure that is no fact's"
    shares = [filed(1, 71_713e6, "3M", unit="shares"), filed(2, 210_636e6, "9M", unit="shares")]
    assert read_as(210636, asked, hits=shares)[0] == 210636, "dollars are not shares"
    assert read_as(210636, "grocery sales in the third quarter and the nine months", hits=[filed(1, 71_713e6, "3M"), nine])[0] \
        == 210636, "either length was asked for"
    fourth = [filed(1, 210_636e6, "FY"), filed(2, 71_713e6, "3M")]
    assert read_as(71713, "grocery sales in the fourth quarter", hits=fourth)[0] == 71713, "a fourth quarter could mean two"


# --- The whole route -------------------------------------------------------------------------

class Queue(Provider):
    name = "fake"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        yield self.replies.pop(0)

    def check_ready(self):
        return None


QUESTION = "What were Apple's total net sales in the fourth quarter of fiscal 2026?"
Q4_FACETS = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "Q4"}],
                        "metric": "total net sales"})
Q4_PLAN = json.dumps({"steps": [step("Apple total net sales fiscal 2026"),
                                step("Apple total net sales nine months ended June 27, 2026", period="Q3")],
                      "calculations": [{"operation": "q4", "inputs": [1, 2], "label": "Apple Q4 fiscal 2026 net sales"}]})
Q4_FIGURES = json.dumps({"figures": [figure(1, 478834, [1]), figure(2, 364357, [2])]})
Q4_TERSE = json.dumps({"claims": [{"text": "Apple's net sales in Q4 fiscal 2026 were $114,477 million.",
                                   "citations": [1, 2]}], "declined": False, "decline_reason": None})
Q4_ANSWER = json.dumps({"claims": [
    {"text": "Apple's net sales for fiscal 2026 were $478,834 million.", "citations": [1]},
    {"text": "Its net sales for the nine months ended June 27, 2026 were $364,357 million.", "citations": [2]},
    {"text": "Apple's net sales in Q4 fiscal 2026 were $114,477 million.", "citations": [1, 2]}],
    "declined": False, "decline_reason": None})


@pytest.mark.decompose_on
def test_a_q4_question_is_split_searched_per_filing_and_worked_out(plain_search, monkeypatch):
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    store = FilingStore({"a-fy26-0": "Total net sales 478,834", "a-q3-26-0": "Nine months total net sales 364,357"})
    provider = Queue(Q4_FACETS, Q4_PLAN, Q4_FIGURES, Q4_ANSWER)
    plan = process(QUESTION, store=store, provider=provider)
    text = answer_now(plan)
    trace = plan.trace
    assert trace.route.name == router.DECOMPOSE and "fourth quarter" in trace.route.reason
    assert [a for _q, a in store.asked] == [("a-fy26",), ("a-q3-26",)], "each step in its own filing"
    assert [c.chunk_id for c, _ in trace.retrieved][:2] == ["a-fy26-0", "a-q3-26-0"]
    answer_prompt = provider.prompts[-1][1]
    assert "= 478,834 - 364,357 = 114,477 million USD, from excerpts 1, 2" in answer_prompt
    assert answer_prompt.index("Worked out by the calculator") < answer_prompt.index("Question:")
    assert "114,477" in text and trace.api_calls == 4, "facets, plan, figures, answer"
    assert {"decompose", "retrieve", "figures", "answer"} <= set(trace.timings)
    record = trace.split.record()
    assert record["steps"][1]["filter"] == ["a-q3-26"] and record["worked"][0]["value"] == 114477


@pytest.mark.decompose_on
def test_the_planner_is_told_when_the_periods_ended(plain_search, monkeypatch):
    from datetime import date

    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    store = FilingStore({"a-fy26-0": "Total net sales 478,834", "a-q3-26-0": "Nine months total net sales 364,357"})
    store.period_ends = lambda: {"a-fy26": date(2026, 9, 26), "a-q3-26": date(2026, 6, 27)}
    provider = Queue(Q4_FACETS, Q4_PLAN, Q4_FIGURES, Q4_ANSWER)
    answer_now(process(QUESTION, store=store, provider=provider))
    assert "- AAPL fiscal 2026: Q3 ended June 27, 2026; the year ended September 26, 2026" in provider.prompts[1][1]


@pytest.mark.decompose_on
def test_a_comparison_with_nothing_to_work_out_makes_no_figures_call(plain_search, monkeypatch):
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    asked = json.dumps({"periods": [{"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "Q1"},
                                    {"ticker": "AAPL", "fiscal_year": 2026, "fiscal_period": "Q3"}],
                        "metric": "Services net sales"})
    plan_reply = json.dumps({"steps": [step("Q1", period="Q1"), step("Q3", period="Q3")], "calculations": []})
    provider = Queue(asked, plan_reply, Q4_ANSWER)
    plan = process("How did Apple's Services sales in Q3 2026 compare with Q1?", store=FilingStore(),
                   provider=provider)
    answer_now(plan)
    assert plan.trace.route.name == router.DECOMPOSE and plan.trace.api_calls == 3
    assert "Worked out by the calculator" not in provider.prompts[-1][1]


@pytest.mark.decompose_on
def test_a_plan_that_fails_searches_as_one_question(plain_search, monkeypatch):
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    provider = Queue(Q4_FACETS, "not json", "still not json", Q4_ANSWER)
    plan = process(QUESTION, store=FilingStore(), provider=provider)
    answer_now(plan)
    trace = plan.trace
    assert trace.route.name == router.RETRIEVAL
    assert any("not split (the plan did not validate)" in n for n in trace.notes)
    assert trace.split.plan is None


class ThinksTooLong(Queue):
    """Runs out of tokens at high effort, once; answers at any lower effort."""

    reasoning_effort = "high"

    def stream(self, system, prompt):
        if self.reasoning_effort == "high":
            self.prompts.append((system, prompt))
            raise OutOfTokens("Bedrock stopped before the reply was complete")
        yield from super().stream(system, prompt)


def test_a_plan_that_runs_out_of_tokens_is_asked_again_at_medium_effort():
    provider = ThinksTooLong(Q4_PLAN)
    split = decompose.plan(QUESTION, None, "a fourth quarter", provider)
    assert split.plan is not None and len(split.plan.steps) == 2
    assert split.reason == decompose.PLANNED_SHORTER and split.cost_a_call
    assert len(provider.prompts) == 2 and provider.reasoning_effort == "high", "the retry used a copy"


# --- Done when: the multi-hop questions pass ---------------------------------------------------

#: Fixed before the first run (NEO, 6.1): at most two of the 15 cross-period cases fail.
MULTI_HOP_FLOOR = 13
#: Was all 6. Lowered by the owner after the second run (2026-12-17, "Lower bar to 5 of 6"):
#: Chevron's 10-Q prints two nine-month net incomes, and no code can choose between them.
Q4_FLOOR = 5


#: The run the bar is read from. 6.1's own runs (split_route.json, row 42) reached 12 of 15 and Q4 4 of 6; the
#: Phase 7 rewrite's full run (row 49) met it with the same split route, and the owner ticked 6.1 on it
#: (2026-12-20, "tick 6.1 as done").
MULTI_HOP_RUN = "phase7_rewrite.json"


def test_the_multi_hop_questions_pass():
    path = RESULTS / MULTI_HOP_RUN
    if not path.exists():
        pytest.skip("run  python -m evaluation.evaluate --name \"Phase 7 rewrite (Opus)\" --out phase7_rewrite ...")
    result = json.loads(path.read_text(encoding="utf-8"))
    cases = result["per_case"]
    cross = {i: c for i, c in cases.items() if c.get("multi_hop_pass") is not None}
    assert len(cross) == 15
    q4 = {i: c["multi_hop_pass"] for i, c in cross.items() if "-q4-" in i}
    assert len(q4) == 6
    assert sum(q4.values()) >= Q4_FLOOR, f"Q4 cases failing: {[i for i, ok in q4.items() if not ok]}"
    passed = sum(c["multi_hop_pass"] for c in cross.values())
    assert passed >= MULTI_HOP_FLOOR, f"{passed} of 15 cross-period cases pass"


# --- The answer states the calculator's figures ----------------------------------------------

def test_the_figures_an_answer_must_state_and_whether_it_does():
    split = q4_split([figure(1, 478834, [1]), figure(2, 364357, [4])])
    decompose.work_out(split, sources=6)
    figures = decompose.required(split)
    assert [w for w, _ in figures] == ["478,834 million USD", "364,357 million USD", "114,477 million USD"]

    def said(*claims, declined=False):
        from schemas import Answer
        if declined:
            return Answer(claims=[], declined=True, decline_reason="The filing does not say.")
        return Answer(claims=[{"text": c, "citations": [1]} for c in claims], declined=False)

    assert decompose.unstated(said("Q4 was $114.5 billion: $478,834 million less $364,357 million."), figures) == []
    assert decompose.unstated(said("Q4 net sales were $114,477 million."), figures) == \
        ["478,834 million USD", "364,357 million USD"]
    assert decompose.unstated(said("Both were $54.5 billion."), [("49.1 billion USD", (49.1, 1))]) == \
        ["49.1 billion USD"], "a changed figure is not the figure"
    assert decompose.unstated(said(declined=True), figures) == []


@pytest.mark.decompose_on
def test_an_answer_that_leaves_out_a_worked_figure_is_asked_again(plain_search, monkeypatch):
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    store = FilingStore({"a-fy26-0": "Total net sales 478,834", "a-q3-26-0": "Nine months total net sales 364,357"})
    provider = Queue(Q4_FACETS, Q4_PLAN, Q4_FIGURES, Q4_TERSE, Q4_ANSWER)
    plan = process(QUESTION, store=store, provider=provider)
    text = answer_now(plan)
    assert "478,834" in text and "364,357" in text
    assert "left out or changed: 478,834 million USD; 364,357 million USD" in provider.prompts[-1][1]
    assert plan.trace.api_calls == 5 and plan.trace.invalid[-1]["error"].startswith("worked figures not stated")


def test_the_judge_reads_the_calculators_results_for_faithfulness_only():
    from evaluation import judge

    record = {"response": "r", "contexts": [{"text": "passage"}],
              "split": {"worked": [{"line": "Q4 = 478,834 - 364,357 = 114,477 million USD"}, {"line": None}]}}
    case = type("Case", (), {"id": "c", "question": "q", "history": [], "answer": "a"})()
    sample = judge.sample_for(case, record)
    assert sample.worked == ("Worked out by a calculator from figures printed in the passages above: "
                             "Q4 = 478,834 - 364,357 = 114,477 million USD.",)
    assert sample.worked[0] in judge.ARGUMENTS["faithfulness"](sample)["retrieved_contexts"]
    assert sample.worked[0] not in judge.ARGUMENTS["context_recall"](sample)["retrieved_contexts"]
    plain = judge.sample_for(case, {**record, "split": None})
    assert sample.key("context_recall", "j") == plain.key("context_recall", "j"), "other grades keep their keys"
    assert sample.key("faithfulness", "j") != plain.key("faithfulness", "j")
