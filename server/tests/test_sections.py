"""Sections of a 10-K and a 10-Q (ROADMAP 4.1): made-up filings with what the 72 real ones showed, then the section of
every golden span, checked by hand in `evaluation/golden_sections.jsonl`."""

import json
from pathlib import Path

import pytest

from evaluation import snapshot as snap
from ingestion import filings, sections
from ingestion.sections import COVER, Section, section_at, section_of

pytestmark = pytest.mark.roadmap("4.1")

GOLDEN_SECTIONS = Path(__file__).resolve().parents[1] / "evaluation" / "golden_sections.jsonl"
FILLER = "The Company designs, manufactures and markets smartphones and services. " * 30


def names(found):
    return [s.name for s in found]


def ten_k(*body_lines: str) -> str:
    """A made-up filing: a cover line, then the lines given."""
    return "\n".join(("UNITED STATES SECURITIES AND EXCHANGE COMMISSION",) + body_lines)


# --- Item headings -----------------------------------------------------------------

def test_a_10k_is_split_by_its_items_and_the_contents_page_is_skipped():
    text = ten_k(
        "FORM 10-K", "TABLE OF CONTENTS",
        "Item 1. | Business | 1", "Item 1A. | Risk Factors | 5",
        "Item 7. | Management’s Discussion and Analysis of Financial Condition and Results of Operations | 24",
        "Item 8. | Financial Statements and Supplementary Data | 31",
        "PART I", "Item 1. Business", FILLER,
        "Item 1A. Risk Factors", FILLER,
        "PART II", "Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations",
        FILLER, "Item 8. Financial Statements and Supplementary Data", FILLER,
    )
    found = sections.sections(text, "10-K")
    assert names(found) == [COVER, "Business", "Risk Factors", "MD&A", "Financial Statements"]
    assert found[0].start == 0 and found[-1].end == len(text)
    assert all(a.end == b.start for a, b in zip(found, found[1:])), "sections tile the text"
    assert found[1].heading == "Item 1. Business"
    assert text.index("Item 1. Business") == found[1].start, "offsets are into the text itself"


@pytest.mark.parametrize("heading", [
    "ITEM 7. | MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",  # Walmart
    "Item 7 — Management’s discussion and analysis of results of operations and financial condition",  # J&J
    "Item 7.Management’s Discussion and Analysis of Financial Condition and Results of Operations",     # Chevron
    "ITEM 7. MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",    # Microsoft
])
def test_the_ways_filings_write_a_heading(heading):
    text = ten_k("Item 1. Business", FILLER, heading, FILLER)
    assert names(sections.sections(text, "10-K")) == [COVER, "Business", "MD&A"]


def test_running_page_headers_and_mentions_of_an_item_start_nothing():
    """Microsoft prints "PART II / Item 8" atop every page; a sentence may begin
    "Item 1A of our Form 10-K". Neither has the Item's own title."""
    text = ten_k("Item 7. Management’s Discussion and Analysis", FILLER,
                 "PART II", "Item 7", FILLER, "Item 1A of our Annual Report describes the risks.", FILLER,
                 "Item 8. Financial Statements and Supplementary Data", FILLER, "PART II", "Item 8", FILLER)
    assert names(sections.sections(text, "10-K")) == [COVER, "MD&A", "Financial Statements"]


def test_an_item_that_opens_with_an_index_is_still_the_heading():
    """Apple's Item 8 begins with an index of its statements, page numbers and all."""
    text = ten_k("Item 7. Management’s Discussion and Analysis", FILLER,
                 "Item 8. Financial Statements and Supplementary Data",
                 "Index to Consolidated Financial Statements | Page",
                 "Consolidated Statements of Operations | 32", "Consolidated Balance Sheets | 34",
                 FILLER, FILLER, FILLER)
    assert names(sections.sections(text, "10-K")) == [COVER, "MD&A", "Financial Statements"]


def test_an_item_8_over_a_page_long_index_of_its_notes_is_still_the_heading():
    """Boeing's and Coca-Cola's list every note with its page: more page-numbered lines than text for a whole page."""
    text = ten_k("Item 7A. Quantitative and Qualitative Disclosures About Market Risk", FILLER,
                 "Item 8. Financial Statements and Supplementary Data", "Index to the Consolidated Financial Statements",
                 "Page", *[f"Note {n} - Something Disclosed | {60 + n}" for n in range(1, 40)],
                 *["The amounts are in millions."] * 25, FILLER, FILLER,
                 "Item 9A. Controls and Procedures", FILLER)
    assert names(sections.sections(text, "10-K")) == [
        COVER, "Market Risk", "Financial Statements", "Controls and Procedures"]


def test_a_contents_entry_listing_statements_under_it_is_not_the_heading():
    """JPMorgan's 10-Q: "Item 1. | Financial Statements" with its statements
    listed under it, page by page - and no page number of its own."""
    text = ten_k(
        "Part I – Financial information | Page", "Item 1. | Financial Statements",
        "Consolidated statements of income | 91", "Consolidated balance sheets | 93",
        "Consolidated statements of cash flows | 95",
        "Item 2. | Management’s Discussion and Analysis of Financial Condition and Results of Operations.",
        "Consolidated Financial Highlights | 3", "Executive Overview | 5",
        "Item 3. | Quantitative and Qualitative Disclosures About Market Risk. | 201",
        "Consolidated financial highlights (unaudited)", FILLER, FILLER,
        "Consolidated statements of income (unaudited)", FILLER, FILLER,
        "Item 3. Quantitative and Qualitative Disclosures About Market Risk.", FILLER,
    )
    assert names(sections.sections(text, "10-Q")) == [COVER, "MD&A", "Financial Statements", "Market Risk"]


def test_a_10q_has_two_parts_numbered_from_1_each():
    text = ten_k(
        "PART I — FINANCIAL INFORMATION", "Item 1. Financial Statements", FILLER,
        "Item 2. Management’s Discussion and Analysis of Financial Condition and Results of Operations", FILLER,
        "Item 4. Controls and Procedures", FILLER,
        "PART II — OTHER INFORMATION", "Item 1. Legal Proceedings", FILLER, "Item 1A. Risk Factors", FILLER,
        "Item 2. Unregistered Sales of Equity Securities and Use of Proceeds", FILLER, "Item 6. Exhibits", FILLER,
    )
    assert names(sections.sections(text, "10-Q")) == [
        COVER, "Financial Statements", "MD&A", "Controls and Procedures", "Legal Proceedings", "Risk Factors",
        "Unregistered Sales and Repurchases", "Exhibits"]


def test_out_of_order_candidates_are_left_out():
    """The longest run of Items in order wins; a stray earlier Item later on is ignored."""
    text = ten_k("Item 1. Business", FILLER, "Item 1A. Risk Factors", FILLER,
                 "Item 7. Management’s Discussion and Analysis", FILLER,
                 "Item 1A. Risk Factors", FILLER, "Item 8. Financial Statements", FILLER)
    found = sections.sections(text, "10-K")
    assert names(found) == [COVER, "Business", "Risk Factors", "MD&A", "Financial Statements"]
    assert section_at(found, text.rindex("Item 1A. Risk Factors")) == "MD&A"


# --- Items that point elsewhere ------------------------------------------------------

def test_content_a_pointer_item_sends_the_reader_to_is_found_by_its_own_headings():
    """Chevron's Items 7 and 8 name the "Financial Table of Contents"; the MD&A
    and statements follow Item 14, under their own (repeated) page headers."""
    text = ten_k(
        "Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations",
        "The index to Management’s Discussion and Analysis is presented in the Financial Table of Contents.",
        "Item 8. Financial Statements and Supplementary Data",
        "The index to Financial Statements and Supplementary Data is presented in the Financial Table of Contents.",
        "Item 14. Principal Accountant Fees and Services",
        "The information is incorporated by reference into this Annual Report on Form 10-K.",
        "Financial Table of Contents | Table of Contents",
        "Management’s Discussion and Analysis of Financial Condition and Results of Operations",
        "Key Financial Results | 35", "Earnings by Major Operating Area | 35",
        "Management’s Discussion and Analysis of Financial Condition and Results of Operations | Financial Table of Contents",
        FILLER, FILLER,
        "Consolidated Statement of Income", FILLER,      # singular: a part of Chevron's MD&A
        "Management’s Discussion and Analysis of Financial Condition and Results of Operations | Financial Table of Contents",
        FILLER,
        "Report of Independent Registered Public Accounting Firm", FILLER, FILLER,
        "Notes to the Consolidated Financial Statements | Financial Table of Contents", FILLER,
        "Item 15. Exhibit and Financial Statement Schedules", FILLER,
    )
    found = sections.sections(text, "10-K")
    assert names(found) == [COVER, "MD&A", "Financial Statements", "Accountant Fees", "MD&A",
                            "Financial Statements", "Exhibits"]
    assert section_at(found, text.index("Consolidated Statement of Income")) == "MD&A"


def test_inside_an_ordinary_item_those_headings_start_nothing():
    """Apple's Item 8 holds the auditor's report; it stays Financial Statements,
    and an MD&A that names "Consolidated financial statements" stays MD&A."""
    text = ten_k("Item 7. Management’s Discussion and Analysis", FILLER,
                 "Consolidated Financial Statements", FILLER,
                 "Item 9A. Controls and Procedures", FILLER,
                 "Report of Independent Registered Public Accounting Firm", FILLER, FILLER)
    assert names(sections.sections(text, "10-K")) == [COVER, "MD&A", "Controls and Procedures"]


def test_a_short_list_naming_those_blocks_is_not_the_block():
    """An exhibits index lists the statements by name; that is not the statements."""
    text = ten_k("Item 15. Exhibits and Financial Statement Schedules", FILLER,
                 "Notes to consolidated financial statements", "Some short list entry",
                 "Item 16. Form 10-K Summary", FILLER)
    assert names(sections.sections(text, "10-K")) == [COVER, "Exhibits", "Form 10-K Summary"]


# --- Edges -----------------------------------------------------------------------------

def test_a_form_without_items_is_all_cover():
    assert sections.sections("Press release text", "8-K") == [Section(COVER, 0, 18)]
    assert sections.sections("", "10-K") in ([], [Section(COVER, 0, 0)])


def test_a_chunk_belongs_where_most_of_it_is():
    found = [Section(COVER, 0, 10), Section("Business", 10, 100), Section("Risk Factors", 100, 200)]
    assert section_of(found, 90, 180) == "Risk Factors"
    assert section_of(found, 5, 60) == "Business"
    assert section_of(found, 150, 160) == "Risk Factors"
    assert section_of(found, -1, -1) == COVER, "a chunk that could not be located"
    assert section_at(found, 100) == "Risk Factors" and section_at(found, 99) == "Business"


def test_the_same_part_has_the_same_name_on_both_forms():
    tenk, tenq = ({name for _, name, _ in sections.ITEMS[form]} for form in ("10-K", "10-Q"))
    assert {"MD&A", "Financial Statements", "Risk Factors", "Market Risk"} <= tenk & tenq



# --- The real snapshot -------------------------------------------------------------------

def pinned_texts():
    snapshot = snap.load()
    paths = dict(zip((f["accession"] for f in snapshot["filings"]), snap.paths(snapshot)))
    if not all(p.exists() for p in paths.values()):
        pytest.skip("pinned filings missing: run  python -m evaluation.snapshot --fresh  (from server/)")
    return snapshot, paths


def test_every_golden_span_is_in_its_section_on_both_forms():
    """The done-when: every golden span's section, as labelled by hand."""
    snapshot, paths = pinned_texts()
    pinned = {f["accession"]: f for f in snapshot["filings"]}
    labels = [json.loads(line) for line in GOLDEN_SECTIONS.read_text(encoding="utf-8").splitlines()]

    from evaluation import golden
    spans = [(case.id, k, span) for case in golden.load() for k, span in enumerate(case.spans)]
    assert [(r["case"], r["span"], r["accession"], r["start_char"]) for r in labels] == [
        (cid, k, s.accession, s.start_char) for cid, k, s in spans], "one label per golden span, in order"
    assert {r["form"] for r in labels} == {"10-K", "10-Q"}
    assert sum(r["form"] == "10-Q" for r in labels) >= 20

    found, wrong = {}, []
    for r in labels:
        f = pinned[r["accession"]]
        if r["accession"] not in found:
            text = filings.load_filing_text(paths[r["accession"]], f["sha256"])
            found[r["accession"]] = sections.sections(text, f["form"])
        got = section_at(found[r["accession"]], r["start_char"])
        if got != r["section"]:
            wrong.append(f"{r['case']}#{r['span']}: {got}, labelled {r['section']}")
    assert not wrong, "\n".join(wrong)


def test_every_pinned_filing_has_its_main_sections():
    """Beyond the golden spans: each 10-K has Business, Risk Factors, MD&A and
    Financial Statements of real length; each 10-Q its statements and MD&A."""
    snapshot, paths = pinned_texts()
    need = {"10-K": ["Business", "Risk Factors", "MD&A", "Financial Statements"],
            "10-Q": ["Financial Statements", "MD&A"]}
    short = []
    for f in snapshot["filings"]:
        text = filings.load_filing_text(paths[f["accession"]], f["sha256"])
        size = {}
        for s in sections.sections(text, f["form"]):
            size[s.name] = size.get(s.name, 0) + s.end - s.start
        for name in need[f["form"]]:
            if size.get(name, 0) < 5_000:
                short.append(f"{filings.source_name(f)}: {name} {size.get(name, 0)} chars")
        if size.get(COVER, 0) > 0.2 * len(text):
            short.append(f"{filings.source_name(f)}: Cover is {size[COVER] / len(text):.0%} of the filing")
    assert not short, "\n".join(short)
