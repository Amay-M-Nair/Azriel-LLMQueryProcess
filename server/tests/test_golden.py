"""The golden set (ROADMAP 1.4): its schema, its checks, and the real file against the pinned filings."""

from datetime import date

import pytest
from pydantic import ValidationError

from evaluation import golden
from evaluation.golden import GoldenCase, QuestionType

pytestmark = pytest.mark.roadmap("1.4")

ACCESSION = "0001234567-26-000001"
TEXT = "Net sales\nTotal net sales | 1,000 | 900\nThe Company had approximately 5,000 employees.\nTotal net sales | 1,000 | 900"
PINNED = {ACCESSION: {"accession": ACCESSION, "ticker": "NWND", "form": "10-Q"}}


def span(quote, start=None):
    start = TEXT.index(quote) if start is None else start
    return {"accession": ACCESSION, "start_char": start, "end_char": start + len(quote), "quote": quote}


def case(**overrides):
    base = {
        "id": "nwnd-employees", "type": "text_lookup",
        "question": "How many employees does Northwind have?",
        "answer": "About 5,000.",
        "spans": [span("approximately 5,000 employees")],
        "about": [{"ticker": "NWND", "fiscal_year": 2026, "fiscal_period": "FY"}],
    }
    return GoldenCase.model_validate(base | overrides)


# --- Schema ------------------------------------------------------------------------------

def test_a_well_formed_case_validates():
    assert case().type is QuestionType.TEXT_LOOKUP


def test_a_span_must_be_as_long_as_its_quote():
    with pytest.raises(ValidationError, match="not 5 characters"):
        case(spans=[{"accession": ACCESSION, "start_char": 0, "end_char": 9, "quote": "Net s"}])


def test_unanswerable_cases_cite_nothing_and_the_rest_cite_something():
    with pytest.raises(ValidationError, match="unanswerable"):
        case(type="unanswerable")
    with pytest.raises(ValidationError, match="unanswerable"):
        case(spans=[])
    assert case(type="unanswerable", spans=[]).spans == []


def test_only_follow_ups_have_history():
    turn = [{"question": "How big is Northwind?", "answer": "Mid-sized."}]
    with pytest.raises(ValidationError, match="follow-up"):
        case(type="follow_up")
    with pytest.raises(ValidationError, match="follow-up"):
        case(history=turn)
    assert case(type="follow_up", history=turn).history


def test_a_cross_period_case_is_about_two_periods():
    one = [{"ticker": "NWND", "fiscal_year": 2026, "fiscal_period": "FY"}]
    with pytest.raises(ValidationError, match="two periods"):
        case(type="cross_period", about=one)
    two = one + [{"ticker": "NWND", "fiscal_year": 2025, "fiscal_period": "FY"}]
    assert len(case(type="cross_period", about=two).about) == 2


def test_a_summary_draws_on_two_spans():
    with pytest.raises(ValidationError, match="two spans"):
        case(type="summary")


def test_unknown_fields_and_bad_ids_are_refused():
    with pytest.raises(ValidationError):
        case(confidence=0.9)
    with pytest.raises(ValidationError):
        case(id="Not An Id")


def test_cases_are_read_from_jsonl(tmp_path):
    path = tmp_path / "golden.jsonl"
    cases = [case(), case(id="nwnd-other", verified={"by": "Reviewer", "on": "2026-11-26"})]
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    assert golden.load(path) == cases
    assert golden.load(path)[1].verified.on == date(2026, 11, 26)


def test_a_bad_line_is_reported_with_its_number(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(case().model_dump_json() + "\n{\"id\": \"broken\"}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        golden.load(path)


# --- Checks against the filings ------------------------------------------------------------

def test_a_quote_that_is_not_at_its_offsets_is_a_problem():
    moved = case(spans=[span("approximately 5,000 employees", start=0)])
    assert golden.problems([moved], text_of=lambda a: TEXT, pinned=PINNED)
    assert golden.problems([case()], text_of=lambda a: TEXT, pinned=PINNED) == []


def test_every_figure_in_the_answer_must_be_in_a_cited_passage():
    def figures(answer, calculation=""):
        return golden.uncited_figures(case(answer=answer, calculation=calculation,
                                           spans=[span("Total net sales | 1,000 | 900", start=10)]))

    assert figures("$1,000 million, up from $900 million.") == []
    assert figures("$1.0 billion.") == [], "millions written as billions, rounded"
    assert figures("$1,000 million, up 11%.") == ["11"], "a derived figure needs a calculation"
    assert figures("$1,000 million, up 11%.", calculation="(1,000 - 900) / 900 = 11.1%") == []
    assert figures("$1,000 million in fiscal 2026, to October 31.") == [], "years and days are not figures"
    assert figures("$1,200 million.") == ["1,200"]
    assert golden.problems([case(answer="About 6,000.")], text_of=lambda a: TEXT, pinned=PINNED)


def test_unknown_filings_companies_and_repeated_ids_are_problems():
    stranger = case(spans=[{**span("approximately 5,000 employees"), "accession": "0009999999-26-000001"}])
    elsewhere = case(id="nwnd-x", about=[{"ticker": "ZZZ", "fiscal_year": 2026}])
    found = golden.problems([stranger, elsewhere, case(id="nwnd-x")], text_of=lambda a: TEXT, pinned=PINNED)
    assert any("not in the snapshot" in p for p in found)
    assert any("ZZZ" in p for p in found)
    assert any("used 2 times" in p for p in found)


def test_coverage_counts_types_10q_cases_and_verification():
    cases = [case(), case(id="nwnd-none", type="unanswerable", spans=[],
                          verified={"by": "Reviewer", "on": "2026-11-26"})]
    cov = golden.coverage(cases, pinned=PINNED)
    assert cov["cases"] == 2 and cov["from_10q"] == 1 and cov["verified"] == 1
    assert cov["by_type"]["text_lookup"] == 1 and cov["by_type"]["unanswerable"] == 1


def test_shortfalls_name_what_is_missing():
    gaps = golden.shortfalls([case()], pinned=PINNED)
    assert any("1 cases" in g for g in gaps)
    assert any("summary" in g for g in gaps)
    assert any("not verified" in g for g in gaps)


# --- The real file -------------------------------------------------------------------------

def test_the_added_questions_hold_and_claim_no_review_they_have_not_had():
    old, added = golden.load(golden.GOLDEN), golden.load(golden.ADDED)
    assert {c.about[0].ticker for c in added}.isdisjoint({c.about[0].ticker for c in old})
    assert {c.type for c in added} == set(QuestionType)
    try:
        assert golden.problems(old + added) == []
    except FileNotFoundError:
        pytest.skip("the pinned filings are not cached: run  python -m evaluation.snapshot")


def test_the_golden_set_is_complete_and_verified():
    cases = golden.load(golden.GOLDEN)
    try:
        assert golden.problems(cases) == []
    except FileNotFoundError:
        pytest.skip("the pinned filings are not cached: run  python -m evaluation.snapshot")
    assert golden.shortfalls(cases) == []
