"""Load filings into Neon: fetch -> parse -> chunk -> embed -> upsert (ROADMAP 2.4).

    python -m db.ingest --snapshot                 # the 72 pinned filings, into DATABASE_URL
    python -m db.ingest --ticker AAPL --latest     # one company's newest filings
    python -m db.ingest --status                   # what is in the database, change nothing
    python -m db.ingest --sections                 # label stored chunks with their section (4.1)
    python -m db.ingest --tables                   # add tables and table chunks to stored filings (4.2)
    python -m db.ingest --facts [--replace]         # add (or read again) the XBRL facts of stored filings (NEO P6)
    python -m db.ingest --reembed                  # re-embed stored chunks with config.EMBED_MODEL (4.6)
    ... --test                                     # the Neon test branch instead

Lives in db/, not ingestion/, so adding it does not mark the evaluation's results stale.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import psycopg

from db.keyword import LakebaseKeyword
from ingestion import sections
from ingestion.chunker import Chunk, chunk_pages
from ingestion.filings import load_filing_text, source_name
from utils import config, logs

log = logs.get(__name__)

COPY_CHUNKS = (
    "COPY chunks (chunk_id, accession, ticker, cik, form, fiscal_year, fiscal_period, section, kind,"
    " page, start_char, end_char, start_word, end_word, words, text, embedding) FROM STDIN WITH (FORMAT BINARY)"
)
COPY_TYPES = ["text", "text", "text", "text", "text", "int4", "text", "text", "text",
              "int4", "int4", "int4", "int4", "int4", "int4", "text", "vector"]


@dataclass(frozen=True)
class Source:
    """One filing to ingest: its snapshot-shaped record and its file on disk."""

    record: dict      # ticker, cik, company, form, accession, filing_date, report_date,
    path: Path        # primary_document, fiscal_year_end, fiscal_year, fiscal_period, sha256


@dataclass
class IngestReport:
    inserted: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # already stored with the same hash
    chunks: int = 0
    seconds: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.replaced)


def snapshot_sources(snapshot: dict, cache_dir: Path | None = None) -> list[Source]:
    """The pinned filings in the order the FAISS index added them (and Neon's
    row ids follow, as the parity check needed): company by
    company, in `snapshot["companies"]` order, each company's filings in
    snapshot order."""
    from evaluation import snapshot as snap

    paths = dict(zip((f["accession"] for f in snapshot["filings"]), snap.paths(snapshot, cache_dir)))
    return [Source(f, paths[f["accession"]])
            for ticker in snapshot["companies"]
            for f in snapshot["filings"] if f["ticker"] == ticker]


def snapshot_chunks(snapshot: dict, cache_dir: Path | None = None) -> list[Chunk]:
    """Every pinned filing's chunks, in ingest order, without embedding: the
    chunks the evaluation searches, for checks that need their text (2.3's
    real-data check, the memory tools).
    """
    import hashlib
    import json
    from dataclasses import asdict

    from ingestion import chunker, document_loader
    from utils import config

    key = hashlib.sha256(json.dumps({
        "filings": [(f["accession"], f["sha256"]) for f in snapshot["filings"]],
        "companies": snapshot["companies"],
        "code": [Path(m.__file__).read_text(encoding="utf-8") for m in (chunker, document_loader, sections)],
        "chunk_words": config.CHUNK_WORDS, "overlap": config.CHUNK_OVERLAP_WORDS,
    }).encode("utf-8")).hexdigest()[:16]
    path = config.SNAPSHOT_CHUNKS_DIR / f"v{snapshot['version']}-{key}.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return [Chunk(**json.loads(line)) for line in f]
    chunks = [c for source in snapshot_sources(snapshot, cache_dir) for c in chunks_of(source)]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    partial.replace(path)
    return chunks


def chunks_of(source: Source) -> list[Chunk]:
    """The filing's chunks: the 1.3 baseline's loader and chunker, plus where
    each one came from (filing) and sits (character offsets, and from 4.1 the
    section of the 10-K or 10-Q holding most of it)."""
    r = source.record
    text = load_filing_text(source.path, r["sha256"])      # refuses a file that is not the pinned one
    chunks = chunk_pages([(1, text)], source=source_name(r))
    found = sections.sections(text, r["form"])
    for chunk in chunks:
        chunk.ticker, chunk.accession, chunk.form = r["ticker"], r["accession"], r["form"]
        chunk.fiscal_year, chunk.fiscal_period = r["fiscal_year"], r["fiscal_period"]
        chunk.section = sections.section_of(found, chunk.start_char, chunk.end_char)
    return chunks


def tables_of(source: Source) -> tuple[list, list[Chunk]]:
    """The filing's data tables (4.2) and their table chunks, with the same
    filing metadata as its text chunks. A table chunk spans the text of the
    rows it holds, so it is scored against the golden spans like any chunk."""
    import bisect
    import re

    from ingestion import tables as tables_
    from ingestion.chunker import _slug
    from utils import config

    r = source.record
    content = source.path.read_bytes()
    text = load_filing_text(source.path, r["sha256"])
    found = tables_.extract(content.decode("utf-8", errors="replace"), text, r["form"])
    starts = [m.start() for m in re.finditer(r"\S+", text)]
    name, chunks = source_name(r), []
    for table in found:
        for part, (body, start, end) in enumerate(tables_.chunk_texts(table, config.CHUNK_WORDS)):
            first = bisect.bisect_left(starts, max(start, 0))
            chunks.append(Chunk(
                text=body, source=name, page=1, chunk_id=f"{_slug(name)}_table{table.index}_part{part}",
                start_word=first, end_word=max(first, bisect.bisect_left(starts, max(end, 0))),
                start_char=start, end_char=end, ticker=r["ticker"], accession=r["accession"], form=r["form"],
                fiscal_year=r["fiscal_year"], fiscal_period=r["fiscal_period"], section=table.section,
                kind="table"))
    return found, chunks


def facts_of(source: Source) -> list:
    """The filing's XBRL facts (NEO P6): each figure as tagged, with its exact period, unit and segment."""
    import hashlib

    from ingestion import facts as facts_

    content = source.path.read_bytes()
    if hashlib.sha256(content).hexdigest() != source.record["sha256"]:
        raise ValueError(f"{source.path.name} is not the pinned file (its hash differs)")
    found, _skipped = facts_.extract(content.decode("utf-8", errors="replace"))
    return found


def stored(conn: psycopg.Connection) -> dict[str, str]:
    """accession -> sha256 of every filing in the database."""
    return dict(conn.execute("SELECT accession, sha256 FROM filings").fetchall())


def write(conn: psycopg.Connection, source: Source, chunks: Sequence[Chunk], vectors: np.ndarray,
          replace: bool, tables: Sequence = (), facts: Sequence = ()) -> None:
    """The filing, its chunks (text, then table), its tables and its XBRL facts, in one transaction."""
    r = source.record
    if len(vectors) != len(chunks):
        raise ValueError(f"{len(vectors)} vectors for {len(chunks)} chunks")
    with conn.transaction():
        if replace:
            conn.execute("DELETE FROM filings WHERE accession = %s", (r["accession"],))   # chunks cascade
        conn.execute(
            "INSERT INTO filings (accession, cik, ticker, company, form, fiscal_year, fiscal_period,"
            " fiscal_year_end, period_end, filed, primary_document, sha256, embed_model)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (r["accession"], r["cik"], r["ticker"], r["company"], r["form"], r["fiscal_year"],
             r["fiscal_period"], r.get("fiscal_year_end") or None, r.get("report_date") or None,
             r["filing_date"], r["primary_document"], r["sha256"], config.EMBED_MODEL),
        )
        copy_chunks(conn, r["cik"], chunks, vectors)
        copy_tables(conn, r["accession"], tables)
        copy_facts(conn, r["accession"], facts)


def copy_chunks(conn: psycopg.Connection, cik: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
    """Chunks by binary COPY, so the vectors arrive as exact float32."""
    with conn.cursor() as cur, cur.copy(COPY_CHUNKS) as copy:
        copy.set_types(COPY_TYPES)
        for chunk, vector in zip(chunks, vectors):
            copy.write_row((
                chunk.chunk_id, chunk.accession, chunk.ticker, cik, chunk.form, chunk.fiscal_year,
                chunk.fiscal_period, chunk.section or None, chunk.kind, chunk.page, chunk.start_char, chunk.end_char,
                chunk.start_word, chunk.end_word, len(chunk.text.split()), chunk.text,
                np.ascontiguousarray(vector, dtype=np.float32),
            ))


def copy_tables(conn: psycopg.Connection, accession: str, tables: Sequence) -> None:
    """A filing's tables (4.2), each as a row of `tables` with its JSONB."""
    import json

    with conn.cursor() as cur, cur.copy(
            "COPY tables (accession, idx, section, caption, start_char, end_char, data) FROM STDIN") as copy:
        for t in tables:
            copy.write_row((accession, t.index, t.section or None, t.caption or None, t.start_char, t.end_char,
                            json.dumps(t.data(), ensure_ascii=False)))


def copy_facts(conn: psycopg.Connection, accession: str, facts: Sequence) -> None:
    """A filing's XBRL facts (NEO P6), one row each."""
    with conn.cursor() as cur, cur.copy(
            "COPY facts (accession, concept, label, period_start, period_end, duration, unit, value, decimals,"
            " dimensions, in_table) FROM STDIN") as copy:
        for f in facts:
            copy.write_row((accession, f.concept, f.label, f.start, f.end, f.duration, f.unit, f.value, f.decimals,
                            f.dimensions, f.in_table))


def ingest(conn: psycopg.Connection, sources: Iterable[Source],
           embed: Callable[[list[str]], np.ndarray] | None = None,
           on_progress: Callable[[str], None] | None = None) -> IngestReport:
    """Store each source not already stored with the same hash.

    `conn` needs pgvector's types registered and the schema migrated. It is
    switched to autocommit so each filing's transaction commits on its own:
    an interrupted run keeps every filing it finished, and a rerun resumes.
    """
    if embed is None:
        from ingestion import embedder

        embed = embedder.embed
    say = on_progress or (lambda _message: None)
    if not conn.autocommit:
        conn.commit()
        conn.autocommit = True
    report, started = IngestReport(), time.monotonic()
    have = stored(conn)
    try:
        for source in sources:
            r = source.record
            name = source_name(r)
            if have.get(r["accession"]) == r["sha256"]:
                report.skipped.append(name)
                continue
            say(f"reading {name}")
            chunks = chunks_of(source)
            found, table_chunks = tables_of(source)
            chunks += table_chunks
            facts = facts_of(source)
            say(f"embedding {len(chunks)} chunks of {name} ({len(table_chunks)} of them table chunks)")
            vectors = embed([c.text for c in chunks])
            replace = r["accession"] in have
            write(conn, source, chunks, vectors, replace, found, facts)
            have[r["accession"]] = r["sha256"]
            (report.replaced if replace else report.inserted).append(name)
            report.chunks += len(chunks)
            log.info("%s %s: %d chunks", "replaced" if replace else "stored", name, len(chunks))
    finally:
        # Even after a failure: the filings written before it changed the keyword statistics.
        if report.changed:
            say("reindexing keyword search")
            LakebaseKeyword.reindex(conn)
    report.seconds = time.monotonic() - started
    return report


# --- Sections for chunks already stored (4.1) -----------------------------------------

def label_sections(conn: psycopg.Connection, cache_dir: Path | None = None,
                   on_progress: Callable[[str], None] | None = None) -> dict[str, int]:
    """Fill `chunks.section` for every stored filing from its cached file, in place.

    Sections change no chunk's text, offsets or vector, so there is nothing to
    re-embed: each filing is re-chunked exactly as it was ingested, its chunks
    are checked against the stored ones (same ids, same offsets, in order), and
    only the section column is written. A filing whose chunks would differ is
    refused, rather than labelled from chunks that are not the ones stored.
    Returns how many chunks each section got.
    """
    from utils import config

    say = on_progress or (lambda _message: None)
    root = Path(cache_dir or config.FILINGS_DIR)
    if not conn.autocommit:
        conn.commit()
        conn.autocommit = True
    filings = conn.execute(
        "SELECT accession, ticker, form, fiscal_year, fiscal_period, primary_document, sha256"
        " FROM filings ORDER BY ticker, fiscal_year, fiscal_period").fetchall()
    counts: dict[str, int] = {}
    for accession, ticker, form, year, period, document, sha256 in filings:
        record = {"accession": accession, "ticker": ticker, "form": form, "fiscal_year": year,
                  "fiscal_period": period, "sha256": sha256}
        chunks = chunks_of(Source(record, root / ticker / str(year) / period / document))
        stored_ = conn.execute("SELECT chunk_id, start_char, end_char FROM chunks"
                               " WHERE accession = %s AND kind = 'text' ORDER BY id", (accession,)).fetchall()
        if stored_ != [(c.chunk_id, c.start_char, c.end_char) for c in chunks]:
            raise ValueError(f"{source_name(record)}: its chunks no longer match the stored ones; re-ingest it")
        with conn.transaction():
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS chunk_sections (chunk_id text PRIMARY KEY, section text)"
                         " ON COMMIT DELETE ROWS")
            with conn.cursor() as cur, cur.copy("COPY chunk_sections (chunk_id, section) FROM STDIN") as copy:
                for c in chunks:
                    copy.write_row((c.chunk_id, c.section))
            conn.execute("UPDATE chunks SET section = s.section FROM chunk_sections s"
                         " WHERE chunks.chunk_id = s.chunk_id AND chunks.section IS DISTINCT FROM s.section")
        for c in chunks:
            counts[c.section] = counts.get(c.section, 0) + 1
        say(f"{source_name(record)}: {len(chunks)} chunks")
    return counts


# --- XBRL facts for filings already stored (NEO P6) -------------------------------------

def add_facts(conn: psycopg.Connection, cache_dir: Path | None = None, replace: bool = False,
              on_progress: Callable[[str], None] | None = None) -> dict[str, int]:
    """Add the XBRL facts of every stored filing that has none yet, read from its cached file.

    With `replace`, every stored filing's facts are read again and replace the old ones (after a change to
    `ingestion.facts`). Nothing else about a filing changes: no chunk, vector or table. Each filing is one
    transaction, so a rerun resumes where an interrupted one stopped.
    """
    from utils import config

    say = on_progress or (lambda _message: None)
    root = Path(cache_dir or config.FILINGS_DIR)
    if not conn.autocommit:
        conn.commit()
        conn.autocommit = True
    which = "" if replace else " WHERE NOT EXISTS (SELECT 1 FROM facts x WHERE x.accession = f.accession)"
    todo = conn.execute(
        "SELECT accession, ticker, form, fiscal_year, fiscal_period, primary_document, sha256 FROM filings f"
        f"{which} ORDER BY ticker, fiscal_year, fiscal_period").fetchall()
    added = {"filings": 0, "facts": 0}
    for accession, ticker, form, year, period, document, sha256 in todo:
        record = {"accession": accession, "ticker": ticker, "form": form, "fiscal_year": year,
                  "fiscal_period": period, "sha256": sha256}
        found = facts_of(Source(record, root / ticker / str(year) / period / document))
        with conn.transaction():
            if replace:
                conn.execute("DELETE FROM facts WHERE accession = %s", (accession,))
            copy_facts(conn, accession, found)
        added["filings"] += 1
        added["facts"] += len(found)
        say(f"{source_name(record)}: {len(found)} facts")
    return added


# --- Tables for filings already stored (4.2) -------------------------------------------

def add_tables(conn: psycopg.Connection, cache_dir: Path | None = None,
               embed: Callable[[list[str]], np.ndarray] | None = None,
               on_progress: Callable[[str], None] | None = None) -> dict[str, int]:
    """Add the tables and table chunks of every stored filing that has none yet.

    Each filing's tables and table chunks go in one transaction, so a rerun
    resumes where an interrupted one stopped. Its text chunks are not touched.
    The live keyword index is reindexed once, at the end, if anything changed.
    """
    from utils import config

    if embed is None:
        from ingestion import embedder

        embed = embedder.embed
    say = on_progress or (lambda _message: None)
    root = Path(cache_dir or config.FILINGS_DIR)
    if not conn.autocommit:
        conn.commit()
        conn.autocommit = True
    todo = conn.execute(
        "SELECT accession, cik, ticker, form, fiscal_year, fiscal_period, primary_document, sha256 FROM filings f"
        " WHERE NOT EXISTS (SELECT 1 FROM tables t WHERE t.accession = f.accession)"
        " ORDER BY ticker, fiscal_year, fiscal_period").fetchall()
    stale = conn.execute("SELECT count(*) FROM filings WHERE embed_model <> %s", (config.EMBED_MODEL,)).fetchone()[0]
    if stale:
        # New table chunks beside text chunks from another model would mix two spaces in one filing.
        raise ValueError(f"{stale} filings are embedded with another model: run  python -m db.ingest --reembed  first")
    added = {"filings": 0, "tables": 0, "chunks": 0}
    try:
        for accession, cik, ticker, form, year, period, document, sha256 in todo:
            record = {"accession": accession, "ticker": ticker, "form": form, "fiscal_year": year,
                      "fiscal_period": period, "sha256": sha256}
            found, chunks = tables_of(Source(record, root / ticker / str(year) / period / document))
            vectors = embed([c.text for c in chunks]) if chunks else np.zeros((0, config.EMBED_DIM), np.float32)
            with conn.transaction():
                copy_chunks(conn, cik, chunks, vectors)
                copy_tables(conn, accession, found)
            added["filings"] += 1
            added["tables"] += len(found)
            added["chunks"] += len(chunks)
            say(f"{source_name(record)}: {len(found)} tables, {len(chunks)} table chunks")
    finally:
        if added["filings"]:
            say("reindexing keyword search")
            LakebaseKeyword.reindex(conn)
    return added


# --- Another embedding model for chunks already stored (4.6) ---------------------------

def reembed(conn: psycopg.Connection, model: str | None = None,
            embed: Callable[[list[str]], np.ndarray] | None = None,
            on_progress: Callable[[str], None] | None = None) -> dict[str, int]:
    """Re-embed every stored filing whose vectors are not from `model`, in place.

    Only `chunks.embedding` and `filings.embed_model` change, both in one
    transaction per filing, so ids, texts and the keyword index stand, and an
    interrupted run resumes with the filings it had not reached.
    """
    model = model or config.EMBED_MODEL
    if embed is None:
        from ingestion import embedder

        def embed(texts):
            return embedder.embed(texts, model=model)
    say = on_progress or (lambda _message: None)
    if not conn.autocommit:
        conn.commit()
        conn.autocommit = True
    todo = conn.execute("SELECT accession, ticker, form, fiscal_year, fiscal_period FROM filings"
                        " WHERE embed_model <> %s ORDER BY ticker, fiscal_year, fiscal_period", (model,)).fetchall()
    done = {"filings": 0, "chunks": 0}
    started = time.monotonic()
    for i, (accession, ticker, form, year, period) in enumerate(todo, 1):
        rows = conn.execute("SELECT id, text FROM chunks WHERE accession = %s ORDER BY id", (accession,)).fetchall()
        vectors = embed([text for _, text in rows]) if rows else np.zeros((0, config.EMBED_DIM), np.float32)
        if len(vectors) != len(rows):
            raise ValueError(f"{len(vectors)} vectors for {len(rows)} chunks")
        with conn.transaction():
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS new_vectors (id bigint PRIMARY KEY, embedding vector)"
                         " ON COMMIT DELETE ROWS")
            with conn.cursor() as cur, cur.copy("COPY new_vectors (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["int8", "vector"])
                for (id_, _), vector in zip(rows, vectors):
                    copy.write_row((id_, np.ascontiguousarray(vector, dtype=np.float32)))
            conn.execute("UPDATE chunks SET embedding = n.embedding FROM new_vectors n WHERE chunks.id = n.id")
            conn.execute("UPDATE filings SET embed_model = %s WHERE accession = %s", (model, accession))
        done["filings"] += 1
        done["chunks"] += len(rows)
        say(f"[{i}/{len(todo)}] {ticker} {form} {year} {period}: {len(rows)} chunks"
            f"  ({time.monotonic() - started:.0f}s)")
    return done


def embed_models(conn: psycopg.Connection) -> dict[str, int]:
    """How many stored filings each embedding model's vectors cover."""
    return dict(conn.execute("SELECT embed_model, count(*) FROM filings GROUP BY embed_model ORDER BY 2 DESC").fetchall())


# --- One company's newest filings ------------------------------------------------

def newest_after(listed: Sequence, newest_stored: str | None) -> list:
    """Of EDGAR's listing (newest first), the filings to add: those filed after
    the newest one already stored for the company. With none stored, its latest
    10-K and everything filed since - one fiscal year to start from."""
    if newest_stored is not None:
        return [f for f in listed if f.filing_date > newest_stored]
    tenk = next((f for f in listed if f.form == "10-K"), None)
    return [f for f in listed if tenk is not None and f.filing_date >= tenk.filing_date]


def latest_sources(conn: psycopg.Connection, ticker: str, client=None) -> list[Source]:
    """Download (or reuse from the cache) the company's filings newer than what
    the database holds, oldest first, so they are stored in filing order."""
    from ingestion import edgar

    ticker = edgar.normalise_ticker(ticker)
    newest = conn.execute("SELECT max(filed)::text FROM filings WHERE ticker = %s", (ticker,)).fetchone()[0]
    with (client or edgar.EdgarClient()) as edgar_client:
        wanted = newest_after(edgar_client.list_filings(ticker), newest)
        downloads = [edgar_client.download(f) for f in reversed(wanted)]
    return [Source(d.record(), d.path) for d in downloads]


# --- CLI -------------------------------------------------------------------------

def status(conn: psycopg.Connection) -> str:
    filings, chunks = conn.execute("SELECT (SELECT count(*) FROM filings), (SELECT count(*) FROM chunks)").fetchone()
    by_company = conn.execute(
        "SELECT ticker, count(*), min(fiscal_year), max(fiscal_year) FROM filings GROUP BY ticker ORDER BY ticker"
    ).fetchall()
    sizes = conn.execute(
        "SELECT pg_total_relation_size('chunks'), pg_total_relation_size('filings'), pg_database_size(current_database())"
    ).fetchone()
    lines = [f"{filings} filings, {chunks} chunks; chunks table {sizes[0] / 1e6:.1f} MB,"
             f" filings {sizes[1] / 1e6:.2f} MB, whole database {sizes[2] / 1e6:.1f} MB"]
    lines += [f"  {t}: {n} filings, fiscal {lo}-{hi}" for t, n, lo, hi in by_company]
    lines += [f"  vectors from {m}: {n} filings" for m, n in embed_models(conn).items()]
    return "\n".join(lines)


def _reusing_snapshot_vectors() -> Callable[[list[str]], np.ndarray]:
    """config.EMBED_MODEL's embed, answering from 4.6's cached vectors of the
    snapshot's text chunks where it has them: the same model and texts, so the
    same vectors (to float rounding), without an hour of CPU."""
    from evaluation import snapshot as snap
    from ingestion import embedder

    known: dict[str, np.ndarray] = {}
    if config.EMBED_MODEL == config.BGE_SMALL:
        import hashlib

        texts = [c.text for c in snapshot_chunks(snap.load())]
        key = hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest()[:16]
        path = config.DATA_DIR / "embeddings" / f"bge-small-{key}.npy"
        if path.exists():
            known = dict(zip(texts, np.load(path)))

    def embed(texts: list[str]) -> np.ndarray:
        missing = sorted({t for t in texts if t not in known})
        if missing:
            known.update(zip(missing, embedder.embed(missing)))
        return np.stack([known[t] for t in texts]) if texts else np.zeros((0, config.EMBED_DIM), np.float32)
    return embed


def main(argv: list[str] | None = None) -> int:
    from pgvector.psycopg import register_vector

    from db import connection, migrate
    from evaluation import snapshot as snap

    parser = argparse.ArgumentParser(prog="python -m db.ingest", description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--snapshot", action="store_true", help="the pinned snapshot's filings")
    what.add_argument("--ticker", help="one company (with --latest)")
    what.add_argument("--status", action="store_true", help="report what is stored, change nothing")
    what.add_argument("--tables", action="store_true",
                      help="add the tables and table chunks of stored filings that have none (4.2)")
    what.add_argument("--facts", action="store_true",
                      help="add the XBRL facts of stored filings that have none (NEO P6)")
    what.add_argument("--reembed", action="store_true",
                      help="re-embed stored chunks not yet embedded with config.EMBED_MODEL, in place (4.6)")
    what.add_argument("--sections", action="store_true",
                      help="label every stored chunk with its 10-K / 10-Q section, without re-embedding (4.1)")
    parser.add_argument("--latest", action="store_true", help="with --ticker: its filings newer than those stored")
    parser.add_argument("--replace", action="store_true", help="with --facts: read every filing's facts again")
    parser.add_argument("--test", action="store_true", help="the Neon test branch (TEST_DATABASE_URL)")
    args = parser.parse_args(argv)
    if args.ticker and not args.latest:
        parser.error("--ticker needs --latest")

    variable = connection.TEST if args.test else connection.LIVE
    try:
        with connection.connect(variable, register_vector=False) as conn:
            applied = migrate.migrate(conn)
            if applied:
                print(f"{variable}: applied {', '.join(applied)}")
            register_vector(conn)
            if args.status:
                print(status(conn))
                return 0
            if args.tables:
                added = add_tables(conn, on_progress=lambda m: print(m, flush=True))
                print(f"{variable}: {added['tables']} tables and {added['chunks']} table chunks"
                      f" added to {added['filings']} filings")
                print(status(conn))
                return 0
            if args.facts:
                added = add_facts(conn, replace=args.replace, on_progress=lambda m: print(m, flush=True))
                print(f"{variable}: {added['facts']} facts added to {added['filings']} filings")
                return 0
            if args.reembed:
                done = reembed(conn, embed=_reusing_snapshot_vectors(), on_progress=lambda m: print(m, flush=True))
                print(f"{variable}: {done['chunks']} chunks of {done['filings']} filings re-embedded"
                      f" with {config.EMBED_MODEL}")
                print(status(conn))
                return 0
            if args.sections:
                counts = label_sections(conn, on_progress=lambda m: print(m, flush=True))
                print(f"{variable}: {sum(counts.values())} chunks labelled")
                for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                    print(f"  {name}: {n}")
                return 0
            if args.snapshot:
                sources = snapshot_sources(snap.load())
            else:
                sources = latest_sources(conn, args.ticker)
                print(f"{args.ticker.upper()}: {len(sources)} filing(s) newer than what is stored")
            report = ingest(conn, sources, on_progress=lambda m: print(m, flush=True))
            print(f"{variable}: {len(report.inserted)} inserted, {len(report.replaced)} replaced, "
                  f"{len(report.skipped)} already stored; {report.chunks} chunks in {report.seconds:.0f}s")
            print(status(conn))
    except (migrate.MigrationError, connection.DatabaseNotConfigured, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
