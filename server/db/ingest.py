"""Load filings into Neon: fetch, parse, chunk, embed, store (ROADMAP 2.4).

    python -m db.ingest --snapshot                 # the pinned filings, into DATABASE_URL
    python -m db.ingest --status                   # what is in the database, change nothing
    ... --test                                     # the Neon test branch instead

One company's new filings: `python -m db.refresh --ticker AAPL`.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import psycopg

from db.keyword import LakebaseKeyword
from ingestion import facts as xbrl, sections, tables as tables_
from ingestion.chunker import Chunk, chunk_text, slug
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
    """The pinned filings, company by company, each company's in snapshot order."""
    from evaluation import snapshot as snap

    paths = dict(zip((f["accession"] for f in snapshot["filings"]), snap.paths(snapshot, cache_dir)))
    return [Source(f, paths[f["accession"]])
            for ticker in snapshot["companies"]
            for f in snapshot["filings"] if f["ticker"] == ticker]


def chunks_of(source: Source) -> list[Chunk]:
    """The filing's text chunks, with the filing each came from and the section holding most of it."""
    r = source.record
    text = load_filing_text(source.path, r["sha256"])      # refuses a file that is not the pinned one
    chunks = chunk_text(text, source=source_name(r))
    found = sections.sections(text, r["form"])
    for chunk in chunks:
        chunk.ticker, chunk.accession, chunk.form = r["ticker"], r["accession"], r["form"]
        chunk.fiscal_year, chunk.fiscal_period = r["fiscal_year"], r["fiscal_period"]
        chunk.section = sections.section_of(found, chunk.start_char, chunk.end_char)
    return chunks


def tables_of(source: Source) -> tuple[list, list[Chunk]]:
    """The filing's data tables, and their table chunks, each spanning the text of the rows it holds."""
    r = source.record
    text = load_filing_text(source.path, r["sha256"])
    found = tables_.extract(source.path.read_bytes().decode("utf-8", errors="replace"), text, r["form"])
    starts = [m.start() for m in re.finditer(r"\S+", text)]
    name, chunks = source_name(r), []
    for table in found:
        for part, (body, start, end) in enumerate(tables_.chunk_texts(table, config.CHUNK_WORDS)):
            first = bisect.bisect_left(starts, max(start, 0))
            chunks.append(Chunk(
                text=body, source=name, page=1, chunk_id=f"{slug(name)}_table{table.index}_part{part}",
                start_word=first, end_word=max(first, bisect.bisect_left(starts, max(end, 0))),
                start_char=start, end_char=end, ticker=r["ticker"], accession=r["accession"], form=r["form"],
                fiscal_year=r["fiscal_year"], fiscal_period=r["fiscal_period"], section=table.section,
                kind="table"))
    return found, chunks


def facts_of(source: Source) -> list:
    """The filing's XBRL facts: each figure as tagged, with its exact period, unit and segment."""
    content = source.path.read_bytes()
    if hashlib.sha256(content).hexdigest() != source.record["sha256"]:
        raise ValueError(f"{source.path.name} is not the pinned file (its hash differs)")
    return xbrl.extract(content.decode("utf-8", errors="replace"))[0]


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
    """A filing's tables, each as a row of `tables` with its JSONB."""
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
    """Store each source not already stored with the same hash. `conn` is switched to autocommit, so each filing commits
    on its own and an interrupted run resumes."""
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
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from pgvector.psycopg import register_vector

    from db import connection, migrate
    from evaluation import snapshot as snap

    parser = argparse.ArgumentParser(prog="python -m db.ingest", description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--snapshot", action="store_true", help="the pinned snapshot's filings")
    what.add_argument("--status", action="store_true", help="report what is stored, change nothing")
    parser.add_argument("--test", action="store_true", help="the Neon test branch (TEST_DATABASE_URL)")
    args = parser.parse_args(argv)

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
            report = ingest(conn, snapshot_sources(snap.load()), on_progress=lambda m: print(m, flush=True))
            print(f"{variable}: {len(report.inserted)} inserted, {len(report.replaced)} replaced, "
                  f"{len(report.skipped)} already stored; {report.chunks} chunks in {report.seconds:.0f}s")
            print(status(conn))
    except (migrate.MigrationError, connection.DatabaseNotConfigured, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
