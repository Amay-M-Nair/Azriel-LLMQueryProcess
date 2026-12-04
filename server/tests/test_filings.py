"""Baseline ingestion of the snapshot (ROADMAP 1.3).

Offline tests cover the minimal HTML loader, the chunk offsets and metadata,
and chunking a tiny made-up snapshot. The last test chunks the real snapshot
and checks it against evaluation/snapshot.json. The FAISS index 1.3 first
filled is retired (NEO, P5): the chunks are stored in Neon by db.ingest (2.4).
"""

import hashlib

import pytest

from db import ingest
from evaluation import snapshot as snap
from ingestion import filings
from ingestion.chunker import chunk_pages
from ingestion.document_loader import html_text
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
    chunks = chunk_pages([(1, text)], source="AAPL 10-K FY2026")
    assert len(chunks) > 5
    for chunk in chunks:
        assert chunk.start_char >= 0
        assert text[chunk.start_char:chunk.end_char] == chunk.text


# --- Chunking a snapshot -------------------------------------------------------------
# The FAISS index these went into is retired (NEO, P5); the same chunks now go
# into Neon through db.ingest (2.4), which checks the storing. Here: what the
# chunks carry, and that a file which is not the pinned one is refused.

def document(words: int, tag: str) -> bytes:
    rows = "".join(f"<p>{tag} paragraph {i}. " + "revenue " * 40 + "</p>" for i in range(words // 40))
    return f"<html><body>{rows}</body></html>".encode()


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Two companies, two filings each, written where the snapshot says they live."""
    cache = tmp_path / "filings"
    monkeypatch.setattr(config, "SNAPSHOT_CHUNKS_DIR", tmp_path / "chunks")
    pinned = []
    for ticker in ("AAA", "BBB"):
        for n, (form, period) in enumerate((("10-Q", "Q1"), ("10-K", "FY"))):
            content = document(800, f"{ticker}-{period}")
            pinned.append({
                "ticker": ticker, "cik": "0000000001", "company": ticker, "form": form,
                "accession": f"{ticker}-{n}", "filing_date": "", "report_date": "",
                "primary_document": f"{ticker.lower()}-{period}.htm", "fiscal_year_end": "1231",
                "fiscal_year": 2025, "fiscal_period": period, "period_source": "cover",
                "sha256": hashlib.sha256(content).hexdigest(), "size": len(content),
            })
            path = cache / ticker / "2025" / period / f"{ticker.lower()}-{period}.htm"
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
    snapshot = {"version": 7, "companies": ["AAA", "BBB"], "years": 1, "filings": pinned}
    return snapshot, cache


def test_every_chunk_carries_its_filings_metadata(tiny):
    snapshot, cache = tiny
    chunks = ingest.snapshot_chunks(snapshot, cache)
    assert {c.source for c in chunks} == {"AAA 10-K FY2025", "AAA 10-Q Q12025", "BBB 10-K FY2025", "BBB 10-Q Q12025"}
    for chunk in chunks:
        record = next(f for f in snapshot["filings"] if filings.source_name(f) == chunk.source)
        assert (chunk.ticker, chunk.accession, chunk.form, chunk.fiscal_year, chunk.fiscal_period) == (
            record["ticker"], record["accession"], record["form"], record["fiscal_year"], record["fiscal_period"])


def test_chunk_offsets_point_into_the_filings_own_text(tiny):
    snapshot, cache = tiny
    chunks = ingest.snapshot_chunks(snapshot, cache)
    pinned = snapshot["filings"][0]
    text = filings.load_filing_text(snap.paths(snapshot, cache)[0], pinned["sha256"])
    for chunk in (c for c in chunks if c.accession == pinned["accession"]):
        assert text[chunk.start_char:chunk.end_char] == chunk.text


def test_the_chunks_are_cached_and_come_back_identical(tiny):
    snapshot, cache = tiny
    first = ingest.snapshot_chunks(snapshot, cache)
    assert len(list(config.SNAPSHOT_CHUNKS_DIR.glob("v7-*.jsonl"))) == 1
    assert ingest.snapshot_chunks(snapshot, cache) == first


def test_a_filing_that_is_not_the_pinned_one_is_refused(tiny):
    snapshot, cache = tiny
    snap.paths(snapshot, cache)[0].write_bytes(b"<p>something else</p>")
    with pytest.raises(ValueError, match="pinned hash"):
        ingest.snapshot_chunks(snapshot, cache)


# --- The real snapshot -------------------------------------------------------------

def test_the_snapshot_is_chunked_as_pinned():
    """Every pinned filing, read from the 1.1 cache under its hash, into the
    chunks the evaluation searches (the same ones Neon holds: NEO, 2.4)."""
    snapshot = snap.load()
    if not all(p.exists() for p in snap.paths(snapshot)):
        pytest.skip("pinned filings missing: run  python -m evaluation.snapshot --fresh  (from server/)")
    chunks = ingest.snapshot_chunks(snapshot)
    pinned = {filings.source_name(f): f for f in snapshot["filings"]}
    # 31,119 until 4.2 fixed Microsoft's tables (one row per line, not one cell): 31,381.
    assert len(chunks) == 31_381, "the count Neon holds for the snapshot"

    per_document = {}
    for chunk in chunks:
        per_document[chunk.source] = per_document.get(chunk.source, 0) + 1
        f = pinned[chunk.source]
        assert (chunk.accession, chunk.form, chunk.fiscal_year, chunk.fiscal_period) == (
            f["accession"], f["form"], f["fiscal_year"], f["fiscal_period"]), chunk.chunk_id
        assert chunk.start_char >= 0, chunk.chunk_id
    assert set(per_document) == set(pinned)
    assert all(per_document[n] >= 50 for n in pinned), "a filing yielded almost no chunks"

    smallest = min(snapshot["filings"], key=lambda f: f["size"])
    path = snap.paths({"filings": [smallest]})[0]
    text = filings.load_filing_text(path, smallest["sha256"])
    for chunk in (c for c in chunks if c.accession == smallest["accession"]):
        assert text[chunk.start_char:chunk.end_char] == chunk.text
