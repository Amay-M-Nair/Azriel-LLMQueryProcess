"""The numeric verifier (ROADMAP 7.3): every figure a claim states is printed in what it cites, the same in
value, unit, period, direction, company and row. Stored tables are built by hand, so no database is needed."""

from __future__ import annotations

import json

import pytest

from backend import numeric_check as nc
from db.tables import StoredRow, StoredTable
from evaluation import verification
from evaluation.evaluate import RESULTS_DIR
from schemas import Answer
from utils import numbers

pytestmark = pytest.mark.roadmap("7.3")


def table(header, rows, caption="", start=0):
    """A stored table whose rows (label, cells) lie one after another from `start`."""
    out, at = [], start
    for label, cells in rows:
        values = []
        for c in cells:
            digits = c.replace("$", "").replace(",", "").replace("%", "").replace("(", "").replace(")", "")
            values.append((-1 if "(" in c else 1) * float(digits) if digits.replace(".", "").isdigit() else None)
        out.append(StoredRow(label, cells, values, at, at + 100))
        at += 100
    return StoredTable(0, caption, "MD&A", header, out)


def answer(*claims) -> Answer:
    return Answer.model_validate({"claims": [{"text": t, "citations": c} for t, c in claims], "declined": False,
                                  "decline_reason": None})


def excerpt(n, tables=(), text="", form="10-Q", ticker="", end=1000):
    return nc.Excerpt(n, text, form, 0, end, list(tables), ticker)


def check(claim, cites, excerpts, worked=()):
    return nc.check_answer(answer((claim, cites)), excerpts, worked)[0]


def status(claim, cites, excerpts, worked=()):
    return [f.status for f in check(claim, cites, excerpts, worked).figures]


JPM = table([["(in millions, except per share)", "Nine months ended Sep 30,"],
             ["3Q25", "2Q25", "1Q25", "4Q24", "3Q24", "2025", "2024"]],
            [("Total net revenue", ["$46,427", "$44,912", "$45,310", "$42,768", "$42,654", "$136,649", "$134,788"])])
WMT = table([["(Amounts in millions)", "Three Months Ended October 31,", "Nine Months Ended October 31,"],
             ["2025", "2024", "2025", "2024"]],
            [("Total revenues", ["179,496", "169,588", "522,507", "500,431"])])
NO_LABEL_CELL = table([["Three Months Ended", "Nine Months Ended"], ["2025", "2024", "2025", "2024"]],
                      [("Total revenues", ["179,496", "169,588", "522,507", "500,431"])], "(in millions)")
APPLE = table([["(In millions)", "2026", "Change", "2025", "Change", "2024"]],
              [("Total net sales", ["$478,834", "15%", "$416,161", "6%", "$391,035"]),
               ("iPhone", ["$254,098", "21%", "$209,586", "4%", "$201,183"])], "(In millions)")
PLAN = table([["Name", "Title", "Adoption date", "Duration(c)", "Aggregate number of shares to be sold(d)"]],
             [("James Dimon(a)", ["Chairman and CEO", "November 10, 2025", "November 10, 2025 - August 7, 2026", "200,000"])])
CHANGES = table([["(in millions)", "2025", "2024", "Change"]],
                [("Net income", ["57,048", "58,471", "(1,423)"]), ("Net sales", ["5,800", "5,000", "800"])])
LCR = table([["", "September 30, 2025"]], [("LCR", ["110%"]), ("Total HQLA(d)", ["946,318"])], "(in millions)")


# --- Reading a claim --------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, written, unit, scale", [
    ("Net sales were $478,834 million in fiscal 2026.", "$478,834 million", "usd", 1e6),
    ("Net sales were $478.8 billion.", "$478.8 billion", "usd", 1e9),
    ("Services grew 14.2% in the year.", "14.2%", "percent", 1.0),
    ("Services grew 14 percent in the year.", "14 percent", "percent", 1.0),
    ("Microsoft employed approximately 223,000 people.", "223,000", "count", 1.0),
    ("Apple repurchased 53.4 million shares.", "53.4 million", "count", 1e6),
    ("Compensation was $200,000.", "$200,000", "usd", 1.0),
])
def test_a_figure_is_read_with_its_unit_and_scale(text, written, unit, scale):
    [fig] = nc.read_figures(text)
    assert (fig.written, fig.unit, fig.scale) == (written, unit, scale)


def test_years_days_forms_and_durations_are_not_figures():
    assert nc.read_figures("In the 10-K for fiscal 2026, filed October 31, 2025, for the 53 weeks ended Dec 28.") == []
    assert nc.read_figures("Apple's year is a 52- or 53\u2011week period.") == []
    assert [nc.checkable(f) for f in nc.read_figures("It reported 3 items.")] == [False]


@pytest.mark.parametrize("text, direction", [
    ("Net income decreased 2.4% from 2024.", -1), ("Revenue increased $5.8 billion, or 5.1%.", +1),
    ("Net sales were up 4%.", +1), ("Operating income fell 7%.", -1), ("Net sales were $478,834 million.", None),
    ("Revenue rose 3% to $10.0 billion.", None),       # the second figure: where it rose to, a level
])
def test_the_direction_a_claim_gives_its_last_figure(text, direction):
    assert nc.read_figures(text)[-1].direction == direction


@pytest.mark.parametrize("text, period", [
    ("for the three months ended September 30, 2025", "3M"), ("in the third quarter of fiscal 2026", "3M"),
    ("for the first nine months of fiscal 2026", "9M"), ("for the fiscal year ended September 26, 2026", "FY"),
    ("in fiscal 2026", "FY"), ("in the fourth quarter of fiscal 2026", "Q4"),
    ("for the three and nine months ended", None), ("as of June 30, 2026", None),
])
def test_the_period_words_name(text, period):
    assert nc.period_of_text(text) == period


def test_percentages_written_in_words_are_read():
    assert nc.word_percent("reserves eight percent higher, and twenty-one percent more") == [8.0, 21.0]


# --- Reading a table's columns ---------------------------------------------------------------------------------

def test_a_column_takes_the_lowest_header_label_that_names_a_period():
    assert nc.column_period(nc.column_labels(JPM, 0, 7), "10-Q") == "3M"           # "3Q25"
    assert nc.column_period(nc.column_labels(JPM, 5, 7), "10-Q") is None            # its group spans only two of seven
    assert nc.column_period(nc.column_labels(WMT, 0, 4), "10-Q") == "3M"
    assert nc.column_period(nc.column_labels(WMT, 2, 4), "10-Q") == "9M"


def test_a_header_row_that_starts_with_a_period_has_no_label_cell():
    assert nc.column_period(nc.column_labels(NO_LABEL_CELL, 0, 4), "10-Q") == "3M"
    assert nc.column_period(nc.column_labels(NO_LABEL_CELL, 3, 4), "10-Q") == "9M"


def test_a_change_or_margin_column_is_not_a_percentage_unless_it_says_so():
    assert nc.cell_unit("800", "Change", "Net sales") is None
    assert nc.cell_unit("12", "% Change", "Net sales") == "percent"
    assert nc.cell_unit("200,000", "Aggregate number of shares to be sold(d)", "James Dimon(a)") == "count"


# --- The check -------------------------------------------------------------------------------------------------------

def test_a_figure_in_the_right_column_is_found():
    r = check("JPMorgan's total net revenue for the three months ended September 30, 2025 was $46,427 million.", [1],
              [excerpt(1, [JPM])])
    [f] = r.figures
    assert (r.verdict, f.status, f.evidence.label, f.evidence.period, f.evidence.scale) == \
        ("supported", nc.FOUND, "Total net revenue", "3M", 1e6)


def test_a_nine_month_figure_for_three_months_is_the_wrong_column():
    assert status("Walmart's total revenues were $522,507 million for the three months ended October 31, 2025.", [1],
                  [excerpt(1, [WMT])]) == [nc.WRONG_COLUMN]
    assert status("Walmart's total revenues were $522,507 million for the nine months ended October 31, 2025.", [1],
                  [excerpt(1, [WMT])]) == [nc.FOUND]
    assert status("Walmart's total revenues were $179,496 million for the three months ended October 31, 2025.", [1],
                  [excerpt(1, [NO_LABEL_CELL])]) == [nc.FOUND]


def test_a_share_count_is_not_pay():
    """NEO R4 case 1."""
    assert status("James Dimon's total compensation for 2025 was $200,000", [1], [excerpt(1, [PLAN], form="10-K")]) \
        == [nc.WRONG_UNIT]
    assert status("James Dimon's plan covers 200,000 shares.", [1], [excerpt(1, [PLAN], form="10-K")]) == [nc.FOUND]


def test_a_dollar_change_in_a_change_column_is_found():
    assert status("Net sales increased $800 million in 2025.", [1], [excerpt(1, [CHANGES], form="10-K")]) == [nc.FOUND]


def test_a_change_the_other_way_is_the_wrong_direction():
    assert status("JPMorgan's net income increased by $1,423 million in 2025.", [1],
                  [excerpt(1, [CHANGES], form="10-K")]) == [nc.WRONG_DIRECTION]
    assert status("JPMorgan's net income decreased by $1,423 million in 2025.", [1],
                  [excerpt(1, [CHANGES], form="10-K")]) == [nc.FOUND]
    prose = excerpt(1, text="Total revenues increased $9.9 billion or 5.8% for the three months ended October 31.")
    assert status("Total revenues decreased $9.9 billion for the three months ended October 31.", [1], [prose]) == \
        [nc.WRONG_DIRECTION]


def test_a_figure_only_in_another_companys_filing_is_the_wrong_company():
    apple = excerpt(1, text="Total net sales | 478,834 | 416,161", form="10-K", ticker="AAPL")
    assert status("Microsoft's total net sales were $478,834 million.", [1], [apple]) == [nc.WRONG_COMPANY]
    assert status("Apple's total net sales were $478,834 million.", [1], [apple]) == [nc.FOUND]
    assert status("Total net sales were $478,834 million.", [1], [apple]) == [nc.FOUND]


def test_a_figure_under_a_row_the_claim_does_not_name_is_the_wrong_row():
    assert status("Apple's total net sales were $209,586 million.", [1], [excerpt(1, [APPLE], form="10-K")]) == \
        [nc.WRONG_ROW]


def test_an_acronym_row_is_named_by_the_words_it_stands_for():
    assert status("JPMorgan's liquidity coverage ratio was 110 percent.", [1], [excerpt(1, [LCR])]) == [nc.FOUND]
    assert status("JPMorgan's high-quality liquid assets were $946,318 million.", [1], [excerpt(1, [LCR])]) == [nc.FOUND]


def test_a_figure_in_an_uncited_excerpt_is_a_wrong_citation_and_one_in_none_is_not_found():
    claim = "Apple's iPhone net sales were $254,098 million in fiscal 2026."
    assert status(claim, [2], [excerpt(1, [APPLE], form="10-K"), excerpt(2, text="Apple makes phones.")]) == [nc.UNCITED]
    assert status("Apple's iPhone net sales were $999,999 million.", [1], [excerpt(1, [APPLE], form="10-K")]) == \
        [nc.NOT_FOUND]


def test_the_calculators_result_counts_only_with_its_inputs_cited():
    line = "Apple Q4 fiscal 2026 total net sales = 478,834 - 364,357 = 114,477 million USD"
    both = [excerpt(1, text="Total net sales | 478,834 | 416,161"), excerpt(2, text="Nine months | 364,357")]
    claim = "Apple's total net sales for the fourth quarter of fiscal 2026 were $114,477 million."
    assert status(claim, [1, 2], both, [line]) == [nc.CALCULATOR]
    assert status(claim, [1], both, [line]) == [nc.CALCULATOR_INPUTS]
    assert status(claim, [1, 2], both) == [nc.NOT_FOUND]
    negative = ["JPM net income change = 57,048 - 58,471 = -1,423 million USD"]
    assert status("JPMorgan's net income rose $1,423 million.", [1, 2],
                  [excerpt(1, text="Net income | 57,048"), excerpt(2, text="Net income | 58,471")], negative) == \
        [nc.NOT_FOUND], "a result the other way is no result"


SALES = table([["(In millions)", "2026", "2025"]], [("iPhone", ["$254,098", "$209,586"])], "(In millions)")


def test_a_change_between_two_cells_of_one_period_in_a_row_the_claim_names_is_derived():
    assert status("Apple's iPhone net sales increased by 21.2% in fiscal 2026.", [1],
                  [excerpt(1, [SALES], form="10-K")]) == [nc.DERIVED]
    assert status("Apple's iPhone net sales decreased by 21.2% in fiscal 2026.", [1],
                  [excerpt(1, [SALES], form="10-K")]) == [nc.NOT_FOUND], "a change the other way is no change"
    assert status("Sales increased by 21.2% in fiscal 2026.", [1], [excerpt(1, [SALES], form="10-K")]) == \
        [nc.NOT_FOUND], "the row has to be named"
    # neighbours of two periods (three months last year, nine months this year) make no change
    assert status("Walmart's total revenues increased $352,919 million.", [1], [excerpt(1, [WMT])]) != [nc.DERIVED]


def test_a_difference_of_two_figures_the_claim_states_is_derived():
    both = excerpt(1, text="Revenue was $50.3 billion in 2024 and $53.8 billion in 2025.")
    assert status("Revenue grew by $3.5 billion, from $50.3 billion in 2024 to $53.8 billion in 2025.", [1], [both]) == \
        [nc.DERIVED, nc.FOUND, nc.FOUND]


def test_a_percentage_written_in_words_is_found():
    e = excerpt(1, text="Proved reserves at year-end 2025 were 10.6 billion barrels, eight percent higher than 2024.")
    assert check("Chevron's reserves were 10.6 billion barrels, an 8% increase.", [1], [e]).verdict == "supported"


def test_us_does_not_end_a_sentence():
    e = excerpt(1, text="Sales to customers in the U.S. were $53.8 billion in 2025. This represents increases of 6.9% "
                        "in 2025.")
    assert check("U.S. sales grew 6.9% in fiscal 2025.", [1], [e]).verdict == "supported"


def test_an_xbrl_fact_is_read_with_its_own_period():
    fact = ("XBRL fact from the WMT 10-Q for fiscal 2026 Q3: Total revenues. Period: the nine months ended October "
            "31, 2025. Concept: Revenues. Value: $522,507 million.")
    [p] = nc.fact_printed(1, fact)
    assert (p.value, p.scale, p.unit, p.period) == (522507, 1e6, "usd", "9M"), "the filing's Q3 is not the figure's"
    assert status("Walmart's total revenues were $522,507 million for the three months ended October 31, 2025.", [1],
                  [excerpt(1, text=fact)]) == [nc.WRONG_COLUMN]
    loss = "XBRL fact from the X 10-K for fiscal 2025 full year: Net loss. Period: the fiscal year ended June 30, 2025. " \
           "Concept: NetIncomeLoss. Value: -$57 million."
    assert nc.fact_printed(1, loss)[0].value == -57


def test_only_rows_mostly_inside_the_excerpt_count():
    far = table([["(In millions)", "2026"]], [("Total net sales", ["$478,834"])], start=5000)
    assert status("Apple's total net sales were $478,834 million.", [1], [excerpt(1, [far], form="10-K")]) == [nc.NOT_FOUND]


def test_the_shared_reader_skips_days_after_a_months_name_only():
    assert numbers.figures_in("on Dec 28 and Omar 5 stores") == [(5.0, 0)]


# --- The offline measure: planted errors ----------------------------------------------------------------------------

def test_each_planted_error_changes_one_thing():
    assert verification.change_figure("Net sales were $478,834 million in fiscal 2026.") == \
        "Net sales were $550,659 million in fiscal 2026."
    assert verification.change_unit("Net sales were $478,834 million in fiscal 2026.") == \
        "Net sales were 478,834 million shares in fiscal 2026."
    assert verification.change_unit("Services grew 14.2% in the year.") == "Services grew $14.2 in the year."
    assert verification.change_period("for the three months ended June 27") == "for the nine months ended June 27"
    assert verification.change_direction("Net income decreased 2.4%.") == "Net income increased 2.4%."
    assert verification.change_company("Apple's net sales rose.") == "Microsoft's net sales rose."
    assert verification.change_figure("Growth was 4% on $10 million.") is None


def test_the_verifier_is_on_record_with_planted_errors_caught():
    path = RESULTS_DIR / "verifier.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.verification numbers --run phase7_rewrite")
    result = json.loads(path.read_text(encoding="utf-8"))
    by_kind = result["planted"]["by_kind"]
    assert by_kind["figure"]["detection"]["value"] > 0.9
    assert by_kind["citation"]["detection"]["value"] > 0.95
    assert by_kind["company"]["detection"]["value"] > 0.8
    assert result["answers_checked"] >= 80


def test_a_form_name_with_a_non_breaking_hyphen_is_not_a_figure():
    assert nc.read_figures("In JPMorgan Chase\u2019s 10\u2011K, ROTCE is a non\u2011GAAP measure.") == []


def test_a_dollar_row_whose_label_names_customers_is_in_dollars():
    segments = table([["(Dollars in Millions)", "September 28, 2025", "September 28, 2025"]],
                     [("Sales to customers", ["$15,563", "8,430"])], "Segment income before tax")
    assert status("Johnson & Johnson's MedTech segment sales were $8,430 million in the third quarter.", [1],
                  [excerpt(1, [segments], form="10-Q")]) == [nc.FOUND]


def test_a_dollar_sign_in_its_own_cell_does_not_make_a_share_count_dollars():
    buybacks = table([["Periods", "Total Number of Shares Purchased", "Average Price Paid Per Share"]],
                     [("Total", ["79,611", "$", "138,004"])], "(in thousands, except per-share amounts)")
    assert status("Apple repurchased 79.611 million shares in the third quarter.", [1],
                  [excerpt(1, [buybacks])]) != [nc.WRONG_UNIT]
