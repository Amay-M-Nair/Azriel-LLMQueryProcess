"""Tables as structured data and as table chunks (ROADMAP 4.2).

Done when: the golden table figures are found in the extracted tables. Every
golden span that sits in a table is checked: the extracted table holding it has
rows spanning it, and every figure the span's quote prints is a value of those
rows.

The made-up tables below are written the way the filings write them: "$" and
")" in cells of their own, spacer cells, header rows of years, layout tables,
hidden blocks, and Microsoft's pretty-printed cells.
"""

import pytest

from evaluation import golden
from evaluation import snapshot as snap
from ingestion import filings, tables
from ingestion.document_loader import html_text

pytestmark = pytest.mark.roadmap("4.2")

INCOME = """
<p>CONSOLIDATED STATEMENTS OF OPERATIONS</p>
<p>(In millions)</p>
<table>
 <tr><td></td><td>2026</td><td></td><td>2025</td></tr>
 <tr><td>Net sales</td><td>$</td><td>478,834</td><td></td><td>$</td><td>416,161</td></tr>
 <tr><td>Cost of sales</td><td>(210,352</td><td>)</td><td></td><td>(195,000</td><td>)</td></tr>
 <tr><td>Gross margin percentage</td><td>46.9</td><td>%</td><td></td><td>45.2</td><td>%</td></tr>
 <tr><td>Other</td><td>—</td><td></td><td>12</td></tr>
</table>
<p>The rest of the page.</p>
"""


def extract(html: str, form: str = "10-K"):
    text = html_text(html)
    return tables.extract(html, text, form), text


def test_figures_are_read_as_numbers():
    assert tables.number("478,834") == 478834
    assert tables.number("$(210,352)") == -210352
    assert tables.number("(1.5)") == -1.5
    assert tables.number("46.9%") == 46.9
    assert tables.number("$ 12") == 12
    for not_a_figure in ("Net sales", "—", "n/m", "", "$", "Q3 2025"):
        assert tables.number(not_a_figure) is None


def test_cells_of_one_figure_are_merged_and_spacers_dropped():
    assert tables.merge(["Net sales", "", "$", "478,834", "", "$", "416,161", ""]) == [
        "Net sales", "$478,834", "$416,161"]
    assert tables.merge(["Cost", "(210,352", ")", "4.7", "%"]) == ["Cost", "(210,352)", "4.7%"]


def test_a_table_becomes_header_rows_and_labelled_rows_placed_in_the_text():
    (table,), text = extract(INCOME)
    assert table.caption == "CONSOLIDATED STATEMENTS OF OPERATIONS (In millions)"
    assert table.header == [["2026", "2025"]]
    assert [(r.label, r.cells, r.values) for r in table.rows] == [
        ("Net sales", ["$478,834", "$416,161"], [478834, 416161]),
        ("Cost of sales", ["(210,352)", "(195,000)"], [-210352, -195000]),
        ("Gross margin percentage", ["46.9%", "45.2%"], [46.9, 45.2]),
        ("Other", ["—", "12"], [None, 12]),
    ]
    assert text[table.start_char:table.end_char] == html_text(INCOME.split("<table>")[1].join(["<table>", ""])
                                                                .split("</table>")[0] + "</table>")
    for row in table.rows:
        assert text[row.start_char:row.end_char].startswith(row.label)
    data = table.data()
    assert data["rows"][0]["values"] == [478834, 416161] and data["caption"] == table.caption


def test_layout_tables_and_hidden_ones_are_not_data():
    html = ("<table><tr><td>ITEM 1.</td><td>BUSINESS</td></tr></table>"            # a heading set in a table
            "<table><tr><td>•</td><td>We sell phones.</td></tr><tr><td>•</td><td>And services.</td></tr></table>"
            "<table><tr><td>Fiscal</td><td>2026</td></tr><tr><td>Fiscal</td><td>2025</td></tr></table>"  # years only
            "<div style='display:none'>" + INCOME + "</div>")
    found, _ = extract(html)
    assert found == []


def test_pretty_printed_cells_still_make_one_row():
    """Microsoft's HTML breaks lines inside cells; html_text puts each cell on a
    line of its own, but a row stays a row here."""
    html = ("<table>\n <tr>\n  <td>\n   <p>\n    <span>Revenue</span>\n   </p>\n  </td>\n"
            "  <td><p><span>$</span></p></td>\n  <td>\n   <p><span>331,839</span></p>\n  </td>\n </tr>\n"
            " <tr>\n  <td><p>Net income</p></td>\n  <td><p>133,749</p></td>\n </tr>\n</table>")
    (table,), text = extract(html)
    assert "Revenue\n$\n331,839" in text, "the text is html_text's, line breaks and all"
    assert [(r.label, r.cells) for r in table.rows] == [("Revenue", ["$331,839"]), ("Net income", ["133,749"])]
    assert all(r.start_char >= 0 for r in table.rows)


def test_rows_printed_twice_are_placed_in_order():
    """Apple's 10-Qs print the same rows for three and for six months in one table."""
    block = "<tr><td>Americas</td><td>1,000</td></tr><tr><td>Europe</td><td>2,000</td></tr>"
    html = f"<table><tr><td>Three Months Ended</td></tr>{block}<tr><td>Six Months Ended</td></tr>{block}</table>"
    (table,), text = extract(html)
    starts = [r.start_char for r in table.rows]
    assert all(s >= 0 for s in starts) and starts == sorted(starts) and len(set(starts)) == len(starts)
    assert all(start < end for _, start, end in tables.chunk_texts(table, max_words=6))


def test_a_long_table_is_split_into_chunks_with_its_header_repeated():
    rows = "".join(f"<tr><td>Line item number {n} of the statement</td><td>{n},000</td><td>{n},500</td></tr>"
                   for n in range(1, 41))
    html = "<p>Segment results</p><table><tr><td></td><td>2026</td><td>2025</td></tr>" + rows + "</table>"
    (table,), text = extract(html)
    parts = tables.chunk_texts(table, max_words=60)
    assert len(parts) > 3
    for body, start, end in parts:
        lines = body.split("\n")
        assert lines[:2] == ["Segment results", "2026 | 2025"], "caption and header on every part"
        assert len(body.split()) <= 60 + 10
        first, last = lines[2], lines[-1]
        assert text[start:end].startswith(first.split(" | ")[0]) and last.split(" | ")[-1] in text[start:end]
    held = [line for body, _, _ in parts for line in body.split("\n")[2:]]
    assert held == [tables.row_line(r) for r in table.rows], "every row once, in order"


# --- The real snapshot -------------------------------------------------------------------

def quote_figures(quote: str) -> list[float]:
    """The figures a golden quote prints: every cell but a row's label."""
    out = []
    for line in quote.split("\n"):
        cells = tables.merge([c.strip() for c in line.split(" | ")])
        if " | " in line and tables.number(cells[0]) is None:
            cells = cells[1:]
        out += [v for v in (tables.number(c) for c in cells) if v is not None]
    return out


def is_table_row(quote: str) -> bool:
    lines = quote.split("\n")
    return any(" | " in line for line in lines) or sum(tables.number(line.strip()) is not None for line in lines) >= 2


def test_the_golden_table_figures_are_in_the_extracted_tables():
    snapshot = snap.load()
    pinned = {f["accession"]: (f, p) for f, p in zip(snapshot["filings"], snap.paths(snapshot))}
    if not all(p.exists() for _, p in pinned.values()):
        pytest.skip("pinned filings missing: run  python -m evaluation.snapshot --fresh  (from server/)")
    cases = golden.load()
    extracted, problems, checked, table_cases = {}, [], 0, set()
    for case in cases:
        for k, span in enumerate(case.spans):
            if not is_table_row(span.quote):
                continue
            f, path = pinned[span.accession]
            if span.accession not in extracted:
                html = path.read_bytes().decode("utf-8", errors="replace")
                extracted[span.accession] = tables.extract(html, filings.load_filing_text(path, f["sha256"]), f["form"])
            table = next((t for t in extracted[span.accession]
                          if t.located and t.start_char <= span.start_char < t.end_char), None)
            if table is None:
                problems.append(f"{case.id}#{k}: in no extracted table")
                continue
            rows = [r for r in table.rows if r.start_char < span.end_char and r.end_char > span.start_char]
            values = [abs(v) for r in rows for v in r.values if v is not None]
            missing = [x for x in quote_figures(span.quote) if not any(abs(abs(x) - v) < 1e-9 for v in values)]
            if not rows or missing:
                problems.append(f"{case.id}#{k}: figures {missing} not in rows {[r.label for r in rows]}")
            checked += 1
            table_cases.add(case.id)
    assert not problems, "\n".join(problems)
    lookups = {c.id for c in cases if c.type == golden.QuestionType.TABLE_LOOKUP}
    assert checked >= 50 and len(lookups & table_cases) >= 20, (checked, len(lookups & table_cases))
