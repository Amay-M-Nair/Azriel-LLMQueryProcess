"""Reading the pinned filings (ROADMAP 1.3): the minimal HTML loader, and chunks that know where they came from."""

import pytest

from db import ingest
from evaluation import snapshot as snap
from ingestion import filings
from ingestion.chunker import chunk_text
from ingestion.document_loader import html_text
from tests.test_db_ingest import make_source
from utils import config

pytestmark = pytest.mark.roadmap("1.3")


# --- The minimal HTML loader ---------------------------------------------------------

def test_hidden_xbrl_facts_scripts_and_styles_are_not_text():
    text = html_text(
        "<html><head><title>t</title><style>p {color: red}</style><script>var x = 1;</script></head><body>"
        '<div style="display: none"><ix:header><ix:hidden>dei:FACT 0000320193</ix:hidden></ix:header></div>'
        "<p>Visible.</p></body></html>"
    )
    assert text == "Visible."


def test_entities_and_no_break_spaces_become_plain_text():
    assert html_text("<p>Management&#8217;s&#160;Discussion &amp; Analysis</p>") == \
        "Management’s Discussion & Analysis"


def test_each_block_is_a_line_and_inline_tags_are_not():
    assert html_text("<p>Revenue grew <b>8</b><span>%</span>.</p><div>Next<br/>line</div>") == \
        "Revenue grew 8%.\nNext\nline"


def test_a_table_row_is_one_line_with_its_cells_joined():
    text = html_text(
        "<table><tr><td><div><span>Net sales</span></div></td><td></td><td><p>$</p></td>"
        "<td>391,035</td></tr><tr><td>Cost of sales</td><td>(210,352)</td></tr></table>"
    )
    assert text == "Net sales | $ | 391,035\nCost of sales | (210,352)"


def test_a_stray_closing_tag_does_not_swallow_the_rest():
    assert html_text("<p>One</span></p><p>Two</p>") == "One\nTwo"


def test_line_breaks_in_the_source_of_a_table_row_do_not_split_it():
    """Microsoft's HTML is pretty-printed, line breaks between and inside cells
    (NEO, 4.2); a row is still one line. Outside tables, source layout is untouched."""
    html = ("<table>\n <tr>\n  <td>\n   <p>Revenue</p>\n  </td>\n  <td><p>$</p></td>\n"
            "  <td>331,839\n  </td>\n </tr>\n <tr><td>Net income</td><td>133,749</td></tr>\n</table>")
    assert html_text(html) == "Revenue | $ | 331,839\nNet income | 133,749"
    assert html_text("<p>One\nTwo</p>") == "One\nTwo"


# --- Chunk offsets -------------------------------------------------------------------

def test_every_chunk_knows_where_it_sits_in_the_text():
    text = "\n".join(f"Paragraph {i}. " + "word " * (17 + i % 30) for i in range(120))
    chunks = chunk_text(text, source="AAPL 10-K FY2026")
    assert len(chunks) > 5
    for chunk in chunks:
        assert chunk.start_char >= 0
        assert text[chunk.start_char:chunk.end_char] == chunk.text


# --- Chunking a filing ---------------------------------------------------------------

def check(source) -> int:
    """Every chunk names its filing and holds the text at its offsets. How many there are."""
    r, chunks = source.record, ingest.chunks_of(source)
    text = filings.load_filing_text(source.path, r["sha256"])
    for chunk in chunks:
        assert (chunk.source, chunk.ticker, chunk.accession, chunk.form, chunk.fiscal_year, chunk.fiscal_period) == (
            filings.source_name(r), r["ticker"], r["accession"], r["form"], r["fiscal_year"], r["fiscal_period"])
        assert text[chunk.start_char:chunk.end_char] == chunk.text, chunk.chunk_id
    return len(chunks)


def test_every_chunk_names_its_filing_and_where_it_sits_in_it(tmp_path):
    source = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY")
    assert check(source) > 2
    source.path.write_bytes(b"<p>something else</p>")
    with pytest.raises(ValueError, match="pinned hash"):
        ingest.chunks_of(source)


def test_the_smallest_pinned_filing_of_each_company_is_chunked_as_neon_holds_it():
    pinned = snap.load()["filings"]
    smallest = [min((f for f in pinned if f["ticker"] == t), key=lambda f: f["size"]) for t in config.TRACKED_TICKERS]
    paths = snap.paths({"filings": smallest})
    if not all(p.exists() for p in paths):
        pytest.skip("pinned filings missing: run  python -m evaluation.snapshot --fresh  (from server/)")
    assert {f["ticker"]: check(ingest.Source(f, p)) for f, p in zip(smallest, paths)} == {
        "AAPL": 85, "MSFT": 281, "JPM": 843, "JNJ": 251, "WMT": 175, "CVX": 189,
        "NVDA": 194, "AMZN": 230, "GOOGL": 185, "META": 535, "TSLA": 149,
        "KO": 266, "DIS": 190, "BA": 171, "UNH": 107}
