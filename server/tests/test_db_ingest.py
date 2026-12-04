"""Loading filings into Neon (ROADMAP 2.4).

Done when: a rerun inserts nothing. Small made-up filings go through the real
loader and chunker into a throwaway schema on the Neon test branch, with a
stand-in embedder (the real one is checked against the FAISS index by hand:
identical vectors, see NEO.md). The checks: what lands in each column, that
rows keep ingest order, that a rerun inserts nothing, that a changed file
replaces its filing, and that a failure leaves no half-written filing.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from db import ingest
from db.store import PgVectorStore
from ingestion import sections
from ingestion.chunker import chunk_pages
from ingestion.document_loader import html_text
from ingestion.filings import source_name
from utils import config

pytestmark = pytest.mark.roadmap("2.4")

PARAGRAPH = ("Total net sales increased 6% compared to the prior year, driven by higher Services revenue "
             "and iPhone sales across the Americas, Europe and Greater China. ")


def html(title: str, paragraphs: int) -> bytes:
    body = "".join(f"<p>{title} paragraph {n}. {PARAGRAPH * 3}</p>" for n in range(paragraphs))
    table = "<table><tr><td>Total net sales</td><td>478,834</td><td>416,161</td></tr></table>"
    return f"<html><body><h1>{title}</h1>{body}{table}<div style='display:none'>hidden</div></body></html>".encode()


def make_source(tmp_path, accession, form, year, period, paragraphs=12, ticker="AAPL", content=None):
    content = content or html(f"{ticker} {form} {period} {year}", paragraphs)
    path = tmp_path / f"{accession}.htm"
    path.write_bytes(content)
    record = {"ticker": ticker, "cik": "0000320193", "company": "Apple Inc.", "form": form,
              "accession": accession, "filing_date": f"{year}-11-01", "report_date": f"{year}-09-27",
              "primary_document": path.name, "fiscal_year_end": "0927", "fiscal_year": year,
              "fiscal_period": period, "sha256": hashlib.sha256(content).hexdigest()}
    return ingest.Source(record, path)


def fake_embed(texts):
    """Deterministic unit vectors, one per text, without loading a model."""
    out = np.zeros((len(texts), config.EMBED_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=config.EMBED_DIM).astype(np.float32)
        out[i] = v / np.linalg.norm(v)
    return out


@pytest.fixture
def db(neon_migrated):
    neon_migrated.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    return neon_migrated


@pytest.fixture
def sources(tmp_path):
    return [make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3"),
            make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY", paragraphs=20)]


def test_filings_and_chunks_land_as_the_baseline_index_had_them(db, sources):
    report = ingest.ingest(db, sources, embed=fake_embed)
    assert report.inserted == ["AAPL 10-Q Q32025", "AAPL 10-K FY2025"] and not report.skipped

    row = db.execute("SELECT ticker, company, form, fiscal_year, fiscal_period, fiscal_year_end, period_end::text,"
                     " filed::text, sha256 FROM filings WHERE accession = %s", (sources[1].record["accession"],)).fetchone()
    assert row == ("AAPL", "Apple Inc.", "10-K", 2025, "FY", "0927", "2025-09-27", "2025-11-01",
                   sources[1].record["sha256"])

    # The chunks are the chunker's own, in order, and each comes back as the same Chunk.
    expected = []
    for s in sources:
        text = html_text(s.path.read_bytes().decode())
        chunks = chunk_pages([(1, text)], source=source_name(s.record))
        found = sections.sections(text, s.record["form"])
        for c in chunks:
            c.ticker, c.accession, c.form = s.record["ticker"], s.record["accession"], s.record["form"]
            c.fiscal_year, c.fiscal_period = s.record["fiscal_year"], s.record["fiscal_period"]
            c.section = sections.section_of(found, c.start_char, c.end_char)
        expected += chunks
    ids = [i for (i,) in db.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
    got = PgVectorStore(db).chunks_by_id(ids)
    assert [got[i] for i in ids] == expected, "same chunks, same order: ids follow ingest order"
    assert report.chunks == len(expected) > 2

    words, text, kind, section, vector = db.execute(
        "SELECT words, text, kind, section, embedding FROM chunks ORDER BY id LIMIT 1").fetchone()
    assert words == len(text.split()) and kind == "text" and section == expected[0].section == "Cover"
    assert np.array_equal(vector.to_numpy(), fake_embed([text])[0]), "binary COPY keeps float32 exact"


def test_a_rerun_inserts_nothing(db, sources):
    ingest.ingest(db, sources, embed=fake_embed)
    before = db.execute("SELECT count(*), max(id) FROM chunks").fetchone()
    calls = []
    again = ingest.ingest(db, sources, embed=lambda t: calls.append(t) or fake_embed(t))
    assert again.inserted == [] and again.replaced == [] and len(again.skipped) == 2
    assert not again.changed and calls == [], "nothing re-read or re-embedded"
    assert db.execute("SELECT count(*), max(id) FROM chunks").fetchone() == before


def test_a_changed_file_replaces_its_filing(db, sources, tmp_path):
    ingest.ingest(db, sources, embed=fake_embed)
    old_count = db.execute("SELECT count(*) FROM chunks WHERE accession = %s",
                           (sources[0].record["accession"],)).fetchone()[0]
    newer = tmp_path / "v2"
    newer.mkdir()
    changed = make_source(newer, "0000320193-25-000071", "10-Q", 2025, "Q3", paragraphs=30)
    report = ingest.ingest(db, [changed], embed=fake_embed)
    assert report.replaced == ["AAPL 10-Q Q32025"]
    sha, n = db.execute("SELECT f.sha256, count(c.id) FROM filings f JOIN chunks c USING (accession)"
                        " WHERE accession = %s GROUP BY f.sha256", (changed.record["accession"],)).fetchone()
    assert sha == changed.record["sha256"] and n > old_count, "the old chunks went with the old file"


def test_a_failure_leaves_no_half_written_filing_and_a_rerun_resumes(db, sources):
    def broken(texts):
        if any("10-K" in t for t in texts):
            return fake_embed(texts)[:-1]            # one vector short: the write must refuse
        return fake_embed(texts)

    with pytest.raises(ValueError, match="vectors for"):
        ingest.ingest(db, sources, embed=broken)
    assert [a for (a,) in db.execute("SELECT accession FROM filings").fetchall()] == [sources[0].record["accession"]]
    assert db.execute("SELECT count(DISTINCT accession) FROM chunks").fetchone()[0] == 1

    resumed = ingest.ingest(db, sources, embed=fake_embed)
    assert resumed.skipped == ["AAPL 10-Q Q32025"] and resumed.inserted == ["AAPL 10-K FY2025"]


def test_a_file_that_does_not_match_its_hash_is_refused(db, tmp_path):
    source = make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3")
    source.path.write_bytes(b"<html>something else</html>")
    with pytest.raises(ValueError, match="pinned hash"):
        ingest.ingest(db, [source], embed=fake_embed)
    assert db.execute("SELECT count(*) FROM filings").fetchone()[0] == 0


# --- Choosing sources (no database) ------------------------------------------------

def test_snapshot_sources_follow_the_baseline_index_order():
    snapshot = {"companies": ["MSFT", "AAPL"], "filings": [
        {"ticker": "AAPL", "fiscal_year": 2025, "fiscal_period": "Q1", "primary_document": "a1.htm", "accession": "a1"},
        {"ticker": "MSFT", "fiscal_year": 2025, "fiscal_period": "FY", "primary_document": "m1.htm", "accession": "m1"},
        {"ticker": "AAPL", "fiscal_year": 2025, "fiscal_period": "FY", "primary_document": "a2.htm", "accession": "a2"},
    ]}
    order = [s.record["accession"] for s in ingest.snapshot_sources(snapshot)]
    assert order == ["m1", "a1", "a2"], "company by company, each in snapshot order"


def filing(form, filed):
    return SimpleNamespace(form=form, filing_date=filed)


LISTED = [filing("10-Q", "2026-08-01"), filing("10-Q", "2026-05-02"), filing("10-Q", "2026-01-30"),
          filing("10-K", "2025-10-31"), filing("10-Q", "2025-08-01")]   # newest first, as EDGAR lists them


def test_latest_takes_what_was_filed_after_the_newest_stored():
    assert ingest.newest_after(LISTED, "2026-01-30") == LISTED[:2]
    assert ingest.newest_after(LISTED, "2026-08-01") == []


def test_latest_for_a_new_company_starts_from_its_last_10k():
    assert ingest.newest_after(LISTED, None) == LISTED[:4]
    assert ingest.newest_after([filing("10-Q", "2026-08-01")], None) == []


# --- Sections (4.1) -----------------------------------------------------------------

def ten_k_with_items() -> bytes:
    """A made-up 10-K with three Items, each long enough for several chunks."""
    parts = [("Item 1. Business", 8), ("Item 1A. Risk Factors", 6),
             ("Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations", 8)]
    body = "".join(f"<p>{heading}</p>" + "".join(f"<p>{PARAGRAPH * 3}</p>" for _ in range(n)) for heading, n in parts)
    return f"<html><body><p>FORM 10-K</p>{body}</body></html>".encode()


@pytest.mark.roadmap("4.1")
def test_chunks_are_stored_with_their_section_and_can_be_labelled_in_place(db, tmp_path):
    """Ingest writes each chunk's section; `label_sections` fills them in for
    chunks stored before 4.1 (here: wiped), from the cached file, without
    touching anything else - and refuses a filing whose chunks have moved."""
    source = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY", content=ten_k_with_items())
    ingest.ingest(db, [source], embed=fake_embed)
    stored = db.execute("SELECT chunk_id, section FROM chunks ORDER BY id").fetchall()
    assert {s for _, s in stored} == {"Business", "Risk Factors", "MD&A"}
    assert [s for _, s in stored] == [c.section for c in ingest.chunks_of(source)]

    cache = tmp_path / "cache"
    (cache / "AAPL" / "2025" / "FY").mkdir(parents=True)
    (cache / "AAPL" / "2025" / "FY" / source.path.name).write_bytes(source.path.read_bytes())
    db.execute("UPDATE chunks SET section = NULL")
    before = db.execute("SELECT id, text, embedding::text FROM chunks ORDER BY id").fetchall()
    counts = ingest.label_sections(db, cache_dir=cache)
    assert db.execute("SELECT chunk_id, section FROM chunks ORDER BY id").fetchall() == stored
    assert db.execute("SELECT id, text, embedding::text FROM chunks ORDER BY id").fetchall() == before
    assert sum(counts.values()) == len(stored)

    db.execute("UPDATE chunks SET start_char = start_char + 1 WHERE id = (SELECT max(id) FROM chunks)")
    with pytest.raises(ValueError, match="no longer match"):
        ingest.label_sections(db, cache_dir=cache)


# --- Tables (4.2) -------------------------------------------------------------------------

def ten_k_with_tables() -> bytes:
    rows = "".join(f"<tr><td>Segment {n} net sales</td><td>$</td><td>{n}1,234</td><td>$</td><td>{n}0,987</td></tr>"
                   for n in range(1, 9))
    table = f"<p>Net sales by segment</p><table><tr><td></td><td>2025</td><td>2024</td></tr>{rows}</table>"
    body = "".join(f"<p>{PARAGRAPH * 3}</p>" for _ in range(6))
    return f"<html><body><p>Item 7. Management’s Discussion and Analysis</p>{body}{table}{body}</body></html>".encode()


@pytest.mark.roadmap("4.2")
def test_tables_and_table_chunks_are_stored_but_not_searched_by_default(db, tmp_path):
    source = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY", content=ten_k_with_tables())
    ingest.ingest(db, [source], embed=fake_embed)
    kinds = dict(db.execute("SELECT kind, count(*) FROM chunks GROUP BY kind").fetchall())
    assert kinds["text"] > 0 and kinds["table"] >= 1
    idx, section, caption, data = db.execute("SELECT idx, section, caption, data FROM tables").fetchone()
    assert (idx, section, caption) == (0, "MD&A", "Net sales by segment")
    assert data["header"] == [["2025", "2024"]] and data["rows"][0]["values"] == [11234, 10987]

    table_chunk = db.execute("SELECT text, start_char, end_char, section FROM chunks WHERE kind = 'table'").fetchone()
    assert table_chunk[0].startswith("Net sales by segment\n2025 | 2024\nSegment 1 net sales | $11,234 | $10,987")
    assert table_chunk[3] == "MD&A" and 0 <= table_chunk[1] < table_chunk[2]

    assert len(PgVectorStore(db)) == kinds["text"], "search reads text chunks unless told otherwise"
    assert len(PgVectorStore(db, kinds=("text", "table"))) == kinds["text"] + kinds["table"]
    assert {c.kind for c in PgVectorStore(db, kinds=("table",)).chunks_by_id(
        [i for (i,) in db.execute("SELECT id FROM chunks WHERE kind = 'table'").fetchall()]).values()} == {"table"}


@pytest.mark.roadmap("4.2")
def test_stored_filings_get_their_tables_added_once(db, tmp_path):
    source = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY", content=ten_k_with_tables())
    ingest.ingest(db, [source], embed=fake_embed)
    before = db.execute("SELECT chunk_id, text, start_char, end_char FROM chunks WHERE kind = 'table' ORDER BY id").fetchall()
    tables_before = db.execute("SELECT idx, data FROM tables ORDER BY idx").fetchall()
    text_before = db.execute("SELECT id, chunk_id FROM chunks WHERE kind = 'text' ORDER BY id").fetchall()
    db.execute("DELETE FROM chunks WHERE kind = 'table'")
    db.execute("DELETE FROM tables")

    cache = tmp_path / "cache"
    (cache / "AAPL" / "2025" / "FY").mkdir(parents=True)
    (cache / "AAPL" / "2025" / "FY" / source.path.name).write_bytes(source.path.read_bytes())
    added = ingest.add_tables(db, cache_dir=cache, embed=fake_embed)
    assert added == {"filings": 1, "tables": len(tables_before), "chunks": len(before)}
    assert db.execute("SELECT chunk_id, text, start_char, end_char FROM chunks WHERE kind = 'table' ORDER BY id"
                      ).fetchall() == before
    assert db.execute("SELECT idx, data FROM tables ORDER BY idx").fetchall() == tables_before
    assert db.execute("SELECT id, chunk_id FROM chunks WHERE kind = 'text' ORDER BY id").fetchall() == text_before
    assert ingest.add_tables(db, cache_dir=cache, embed=fake_embed)["filings"] == 0, "a rerun adds nothing"
