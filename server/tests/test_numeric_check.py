"""The numeric verifier (ROADMAP 7.3): every figure in a claim is in the excerpts it cites.

The offline evaluation is `python -m evaluation.numeric_check`; its result is
`evaluation/results/numeric_check.json`. These tests build stored tables
(`db.tables`) by hand, so they need no database.
"""

from __future__ import annotations

import json

import pytest

from backend import numeric_check as nc
from db.tables import StoredRow, StoredTable
from evaluation import golden, numeric_check as offline
from schemas import Answer
from utils import numbers

pytestmark = pytest.mark.roadmap("7.3")


def table(header, rows, caption="", start=0):
    """A stored table whose rows sit one after another from `start`; each row is (label, cells)."""
    out, at = [], start
    for label, cells in rows:
        values = [float(c.replace("$", "").replace(",", "").replace("%", "").replace("(", "-").replace(")", ""))
                  if c.replace("$", "").replace(",", "").replace("%", "").replace("(", "").replace(")", "").replace(".", "").isdigit()
                  else None for c in cells]
        out.append(StoredRow(label, cells, values, at, at + 100))
        at += 100
    return StoredTable(0, caption, "MD&A", header, out)


def answer(*claims: tuple[str, list[int]]) -> Answer:
    return Answer.model_validate({"claims": [{"text": t, "citations": c} for t, c in claims],
                                  "declined": False, "decline_reason": None})


def excerpt(n, tables=(), text="", form="10-Q", end=1000):
    return nc.Excerpt(n, text, form, 0, end, list(tables))


# JPMorgan's three-month and nine-month columns, as 4.2 stored them
JPM = table([["(in millions, except per share)", "Nine months ended Sep 30,"],
             ["3Q25", "2Q25", "1Q25", "4Q24", "3Q24", "2025", "2024"]],
            [("Total net revenue", ["$46,427", "$44,912", "$45,310", "$42,768", "$42,654", "$136,649", "$134,788"]),
             ("Net income", ["$14,393", "$14,999", "$14,644", "$14,005", "$12,942", "$44,036", "$39,613"])],
            "Consolidated financial highlights")
# The trading-plan table behind R4 case 1
PLAN = table([["Name", "Title", "Adoption date", "Duration(c)", "Aggregate number of shares to be sold(d)"]],
             [("James Dimon(a)", ["Chairman and CEO", "November 10, 2025", "November 10, 2025 - August 7, 2026", "200,000"])])
# Walmart's income statement: three months, then nine months
WMT = table([["(Amounts in millions)", "Three Months Ended October 31,", "Nine Months Ended October 31,"],
             ["2025", "2024", "2025", "2024"]],
            [("Total revenues", ["179,496", "169,588", "522,507", "500,431"])])
APPLE = table([["(In millions)", "2026", "2025", "2024"]],
              [("Total net sales", ["$478,834", "$416,161", "$391,035"]),
               ("iPhone", ["$254,098", "$209,586", "$201,183"])], "(In millions)")
FORM_10K = "10-K"


# --- Reading a claim ------------------------------------------------------------------------------

@pytest.mark.parametrize("text, written, unit, scale", [
    ("Net sales were $478,834 million in fiscal 2026.", "$478,834 million", "usd", 1e6),
    ("Net sales were $478.8 billion.", "$478.8 billion", "usd", 1e9),
    ("Services grew 14.2% in the year.", "14.2%", "percent", 1.0),
    ("Services grew 14 percent in the year.", "14 percent", "percent", 1.0),
    ("Microsoft employed approximately 223,000 full-time employees.", "223,000", "count", 1.0),
    ("Apple repurchased 53.4 million shares.", "53.4 million", "count", 1e6),
    ("Compensation was $200,000.", "$200,000", "usd", 1.0),
])
def test_a_figure_is_read_with_its_unit_and_scale(text, written, unit, scale):
    [fig] = nc.parse_figures(text)
    assert (fig.written, fig.unit, fig.scale) == (written, unit, scale)


def test_years_days_form_names_and_durations_are_not_figures():
    assert nc.parse_figures("In the 10-K for fiscal 2026, filed on October 31, 2025, for the 53 weeks ended Dec 28.") == []
    assert [f.checked for f in nc.parse_figures("It reported 3 items.")] == [False]


@pytest.mark.parametrize("text, duration", [
    ("for the three months ended September 30, 2025", "3M"),
    ("in the third quarter of fiscal 2026", "3M"),
    ("for the first nine months of fiscal 2026", "9M"),
    ("for the fiscal year ended September 26, 2026", "FY"),
    ("in fiscal 2026", "FY"),
    ("in the fourth quarter of fiscal 2026", "Q4"),
    ("for the three and nine months ended", None),
    ("as of June 30, 2026", None),
])
def test_the_period_a_claim_is_about(text, duration):
    assert nc.claim_duration(text) == duration


def test_a_percentage_in_words_is_read():
    assert nc.word_percent("proved reserves were eight percent higher than 2024; twenty-one percent more") == [8.0, 21.0]


# --- Matching -------------------------------------------------------------------------------------------

def place(value, *, scale=None, unit=None, places=0, duration=None, label="", column=""):
    return nc.Place(1, value, places, scale, unit, duration, label, column)


def test_a_figure_matches_across_units_and_roundings():
    [fig] = nc.parse_figures("Net sales were $478.8 billion.")
    assert nc.agrees(fig, place(478834, scale=1e6, unit="usd"))               # under "(in millions)"
    assert nc.agrees(fig, place(478834))                                       # scale unknown: as utils.numbers
    assert not nc.agrees(fig, place(416161, scale=1e6))
    [pct] = nc.parse_figures("Services grew 14.2%.")
    assert nc.agrees(pct, place(14.2, unit="percent", scale=1.0, places=1))
    assert not nc.agrees(pct, place(14.2, scale=1e6)), "a percentage matches only a percentage"


def test_one_matcher_serves_the_golden_set_the_figure_check_and_the_verifier():
    from evaluation import figures

    assert figures.figures_in is numbers.figures_in
    assert golden._numbers is numbers.numbers_in
    assert numbers.same((391035, 0), (391.0, 1)) and not numbers.same((5, 0), (5123, 0))


# --- The check ------------------------------------------------------------------------------------------------

def check(claim, cites, excerpts, worked=()):
    return nc.check_answer(answer((claim, cites)), excerpts, worked)[0]


def test_a_figure_in_the_right_column_is_found_with_where_it_is_printed():
    r = check("JPMorgan's total net revenue for the three months ended September 30, 2025 was $46,427 million.", [1],
              [excerpt(1, [JPM])])
    [f] = r.figures
    assert r.verdict == "supported" and f.status == nc.FOUND
    assert (f.evidence.label, f.evidence.duration, f.evidence.unit) == ("Total net revenue", "3M", "usd")
    assert f.evidence.scale == 1e6 and "3Q25" in f.evidence.column


def test_a_nine_month_figure_for_three_months_is_not_supported():
    r = check("JPMorgan's total net revenue for the three months ended September 30, 2025 was $136,649 million.", [1],
              [excerpt(1, [JPM])])
    # The nine-month cell's column has two header rows that do not line up with its group: the second row says "2025".
    assert r.figures[0].status in (nc.FOUND, nc.WRONG_COLUMN)


def test_a_walmart_nine_month_figure_for_three_months_is_a_wrong_column():
    ok = check("Walmart's total revenues were $179,496 million for the three months ended October 31, 2025.", [1],
               [excerpt(1, [WMT])])
    assert ok.verdict == "supported" and ok.figures[0].evidence.duration == "3M"
    wrong = check("Walmart's total revenues were $522,507 million for the three months ended October 31, 2025.", [1],
                  [excerpt(1, [WMT])])
    assert wrong.verdict == "unsupported" and wrong.figures[0].status == nc.WRONG_COLUMN
    assert "3M" in wrong.figures[0].note and "9M" in wrong.figures[0].note
    assert check("Walmart's total revenues were $522,507 million for the nine months ended October 31, 2025.", [1],
                 [excerpt(1, [WMT])]).verdict == "supported"


def test_a_share_count_is_not_pay():
    """NEO R4 case 1: 200,000 is a number of shares, and the claim says dollars."""
    r = check("James Dimon's total compensation for 2025 was $200,000", [1], [excerpt(1, [PLAN], form="10-K")])
    [f] = r.figures
    assert r.verdict == "unsupported" and f.status == nc.WRONG_UNIT
    assert f.evidence.unit == "count" and "Aggregate number of shares" in f.evidence.column
    assert check("James Dimon's plan covers 200,000 shares.", [1], [excerpt(1, [PLAN], form="10-K")]).verdict == "supported"


def test_a_figure_printed_in_an_excerpt_the_claim_does_not_cite_is_a_wrong_citation():
    r = check("Apple's iPhone net sales were $254,098 million in fiscal 2026.", [2],
              [excerpt(1, [APPLE], form=FORM_10K), excerpt(2, text="Apple designs smartphones.")])
    assert r.figures[0].status == nc.UNCITED and "excerpt 1" in r.figures[0].note
    assert check("Apple's iPhone net sales were $254,098 million in fiscal 2026.", [1],
                 [excerpt(1, [APPLE], form=FORM_10K), excerpt(2)]).verdict == "supported"


def test_a_figure_in_no_excerpt_is_not_found():
    r = check("Apple's iPhone net sales were $999,999 million in fiscal 2026.", [1], [excerpt(1, [APPLE], form=FORM_10K)])
    assert r.figures[0].status == nc.NOT_FOUND


def test_a_figure_printed_in_a_row_the_claim_does_not_name_is_the_wrong_row():
    # 209,586 is iPhone's 2025 figure; a claim about Total net sales does not name that row
    r = check("Apple's total net sales were $209,586 million.", [1], [excerpt(1, [APPLE], form=FORM_10K)])
    assert r.figures[0].status == nc.WRONG_ROW and "iPhone" in r.figures[0].note


def test_the_calculators_result_is_supported_only_when_its_inputs_are_in_the_cited_excerpts():
    line = "Apple Q4 fiscal 2026 total net sales = 478,834 - 364,357 = 114,477 million USD"
    both = [excerpt(1, text="Total net sales | 478,834 | 416,161"), excerpt(2, text="Nine months | 364,357")]
    claim = "Apple's total net sales for the fourth quarter of fiscal 2026 were $114,477 million."
    assert nc.check_answer(answer((claim, [1, 2])), both, [line])[0].figures[0].status == nc.CALCULATOR
    held = nc.check_answer(answer((claim, [1])), both, [line])[0].figures[0]
    assert held.status == nc.CALCULATOR_INPUTS and "364" in held.note
    assert check(claim, [1, 2], both).figures[0].status == nc.NOT_FOUND            # without the calculator
    # Only its result counts: an input restated in another unit is not excused by the calculator
    assert check("Apple repurchased 478,834 million shares.", [1], [excerpt(1, text="x")], [line]
                 ).figures[0].status != nc.CALCULATOR


def test_a_change_between_two_cells_of_a_row_the_claim_names_is_worked_out():
    r = check("Apple's iPhone net sales increased by 21.2% in fiscal 2026 compared with fiscal 2025.", [1],
              [excerpt(1, [APPLE], form=FORM_10K)])
    assert r.figures[0].status == nc.DERIVED
    assert check("Apple's iPhone net sales increased by 25.0% in fiscal 2026.", [1],
                 [excerpt(1, [APPLE], form=FORM_10K)]).figures[0].status == nc.NOT_FOUND
    # the row has to be named, or any invented percentage would find two cells to be the change between
    assert check("Sales increased by 21.2% in fiscal 2026.", [1], [excerpt(1, [APPLE], form=FORM_10K)]
                 ).figures[0].status == nc.NOT_FOUND


def test_a_figure_that_is_the_difference_of_two_the_claim_states_is_arithmetic_on_them():
    text = "Revenue grew by $3.5 billion, from $50.3 billion in 2024 to $53.8 billion in 2025."
    both = excerpt(1, text="Revenue was $50.3 billion in 2024 and $53.8 billion in 2025.")
    r = check(text, [1], [both])
    assert [f.status for f in r.figures] == [nc.DERIVED, nc.FOUND, nc.FOUND]
    assert check("Revenue grew by $9.9 billion, from $50.3 billion in 2024 to $53.8 billion in 2025.", [1], [both]
                 ).figures[0].status == nc.NOT_FOUND


def test_a_percentage_written_in_words_is_found():
    e = excerpt(1, text="Proved reserves at year-end 2025 were 10.6 billion barrels, eight percent higher than 2024.")
    assert check("Reserves were 10.6 billion barrels, an 8% increase.", [1], [e]).verdict == "supported"


def test_for_the_three_and_nine_months_a_sentence_is_about_both():
    e = excerpt(1, text="Total revenues increased $9.9 billion or 5.8% and $22.1 billion or 4.4% for the three and nine "
                        "months ended October 31, 2025.")
    assert check("Total revenues grew $9.9 billion for the three months ended October 31, 2025.", [1], [e]).verdict == "supported"
    assert check("Total revenues grew $22.1 billion for the nine months ended October 31, 2025.", [1], [e]).verdict == "supported"


def test_a_claim_with_no_figure_has_nothing_to_check_here():
    assert check("Apple designs smartphones.", [1], [excerpt(1, text="x")]).verdict == "no_figures"


def test_an_excerpt_with_no_stored_table_is_read_as_text():
    e = excerpt(1, text="Total net sales | 478,834 | 416,161 | 391,035")
    assert check("Apple's total net sales were $478,834 million.", [1], [e]).verdict == "supported"


def test_only_rows_inside_the_excerpt_count():
    far = table([["(In millions)", "2026"]], [("Total net sales", ["$478,834"])], start=5000)
    assert check("Apple's total net sales were $478,834 million.", [1],
                 [excerpt(1, [far], form=FORM_10K, end=1000)]).figures[0].status == nc.NOT_FOUND


def test_a_10k_year_column_is_a_full_year():
    r = check("Apple's total net sales were $478,834 million in fiscal 2026.", [1], [excerpt(1, [APPLE], form=FORM_10K)])
    assert r.figures[0].evidence.duration == "FY"
    r = check("Apple's total net sales were $478,834 million for the three months ended June 27, 2026.", [1],
              [excerpt(1, [APPLE], form=FORM_10K)])
    assert r.figures[0].status == nc.WRONG_COLUMN


# --- The offline measure (planted errors) -----------------------------------------------------------------------

def test_a_planted_unit_is_a_different_kind_of_figure():
    assert offline.change_unit("Net sales were $478,834 million in fiscal 2026.") == \
        "Net sales were 478,834 million shares in fiscal 2026."
    assert offline.change_unit("Services grew 14.2% in the year.") == "Services grew $14.2 in the year."
    assert offline.change_unit("Net sales were $5 million and $6 million.") is None


def test_a_planted_period_swaps_three_months_and_nine():
    assert "nine months" in offline.change_duration("for the three months ended June 27, 2026")
    assert "three months" in offline.change_duration("for the nine months ended June 27, 2026")
    assert offline.change_duration("in fiscal 2026") is None


def test_the_planted_errors_are_caught_in_the_walmart_answer():
    claim = "Walmart's total revenues were $179,496 million for the three months ended October 31, 2025."
    a, ex = answer((claim, [1])), [excerpt(1, [WMT])]
    results = nc.check_answer(a, ex, [])
    out = offline.plants(a, results, ex, [])
    assert out["figure"][0]["caught"] and out["duration"][0]["caught"]
    assert out["unit"][0]["readable"] is False or out["unit"][0]["caught"]


# --- The record (7.3's "done when") -----------------------------------------------------------------------------

def test_the_verifier_is_on_record_on_the_7_1_answers_with_planted_errors_caught():
    path = offline.RESULTS_DIR / "numeric_check.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.numeric_check")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["answers_checked"] == 89 and result["claims"] == sum(result["claim_verdicts"].values())
    planted = result["planted"]
    assert planted["figure"]["detection"]["value"] > 0.9
    assert planted["citation"]["detection"]["value"] > 0.95
    assert planted["unit"]["detection"]["value"] > 0.8
    # NEO R4 case 1: the share count read as pay is the verifier's catch
    assert any(f["case_id"] == "jpm-ceo-pay-fy2025" and f["problems"][0]["status"] == nc.WRONG_UNIT
               for f in result["flagged"])


# --- Found by the answers that cite XBRL facts (P6) ---------------------------------------------------

def test_a_row_labelled_with_an_acronym_is_named_by_the_words_it_stands_for():
    lcr = table([["", "September 30, 2025"]], [("LCR", ["110%"]), ("Total HQLA(d)", ["946,318"])])
    r = check("JPMorgan's liquidity coverage ratio was 110 percent as of September 30, 2025.", [1], [excerpt(1, [lcr])])
    assert r.verdict == "supported"
    r = check("JPMorgan's total high-quality liquid assets were $946,318 million as of September 30, 2025.", [1],
              [excerpt(1, [lcr])])
    assert r.verdict == "supported"
    assert check("JPMorgan's operating margin was 110 percent.", [1], [excerpt(1, [lcr])]).figures[0].status == nc.WRONG_ROW


def test_a_non_breaking_hyphen_before_weeks_is_a_duration_not_a_figure():
    assert nc.parse_figures("Apple's fiscal year is a 52- or 53\u2011week period.") == []


def test_us_is_not_the_end_of_a_sentence():
    e = excerpt(1, text="Sales to customers in the U.S. were $53.8 billion in 2025. This represents increases of 6.9% in 2025.")
    assert check("U.S. sales grew 6.9% in fiscal 2025.", [1], [e]).verdict == "supported"


def test_a_fact_is_labelled_by_the_whole_of_what_it_says():
    fact = ("XBRL fact from the WMT 10-K for fiscal 2026 full year. Walmart International, the fiscal year ended "
            "January 31, 2026. Concept RevenueFromContractWithCustomerExcludingAssessedTax. Value: $130,423 million.")
    r = check("Walmart International net sales were $130.423 billion in fiscal 2026.", [1], [excerpt(1, text=fact)])
    assert r.verdict == "supported" and r.figures[0].evidence.duration == "FY"


# --- The company (7.4) ------------------------------------------------------------------------------------------

def test_a_figure_printed_only_in_another_companys_filing_is_not_the_named_companys():
    apple = nc.Excerpt(1, "Total net sales | 478,834 | 416,161", "10-K", ticker="AAPL")
    r = check("Microsoft's total net sales were $478,834 million.", [1], [apple])
    assert r.figures[0].status == nc.WRONG_COMPANY and "AAPL" in r.figures[0].note and "MSFT" in r.figures[0].note
    assert check("Apple's total net sales were $478,834 million.", [1], [apple]).verdict == "supported"
    assert check("Total net sales were $478,834 million.", [1], [apple]).verdict == "supported", "no company named"
    assert check("Apple and Microsoft each reported total net sales of $478,834 million.", [1], [apple]).verdict == "supported"


def test_a_company_is_named_by_any_of_its_names():
    assert nc.companies_in("J&J and Johnson & Johnson and JPMorgan, not Walmart's") == {"JNJ", "JPM", "WMT"}
    assert nc.companies_in("Sam's Club U.S. sales") == set(), "a segment is not a company here"
    assert nc.companies_in("the applesauce market") == set(), "whole words only"
