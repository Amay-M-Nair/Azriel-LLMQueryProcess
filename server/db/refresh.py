"""Add each tracked company's new 10-K and 10-Q filings to the live index (ROADMAP 2.7).

    python -m db.refresh               # every tracked company, into DATABASE_URL
    python -m db.refresh --dry-run     # what would be added; downloads and stores nothing
    python -m db.refresh --test        # the Neon test branch instead
    python -m db.refresh --ticker AAPL --ticker MSFT

For each company in `config.TRACKED_TICKERS`, EDGAR's listing (1.1) is compared
with what `filings` already holds, by accession number, and each 10-K or 10-Q
that is new, and filed no earlier than the newest one stored, goes through 2.4's
ingest: fetch, parse, chunk, embed, store, then reindex the keyword search.
EDGAR's recent listing reaches back years, so "not stored" alone would pull in
history from before the index began.

It writes to the live index only, and never touches the pinned snapshot: its
filings are already stored, and the refresh only inserts. The evaluation reads
the snapshot's filings alone (and its own keyword table), so a refresh never
moves a score.

A failure on one company is logged and the others carry on; the run exits 1 if
any company failed. Every run appends what it found and added to
data/refresh_log.jsonl, for whatever runs it on a schedule (9.4).

Lives in db/ rather than ingestion/ (where ROADMAP.md names it), as 2.4 does,
so that adding it does not mark the evaluation's results stale.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

import numpy as np
import psycopg

from db.ingest import Source, ingest
from ingestion.filings import source_name
from utils import config, logs

log = logs.get(__name__)

LOG_PATH = config.DATA_DIR / "refresh_log.jsonl"


@dataclass
class CompanyResult:
    ticker: str
    found: list[str] = field(default_factory=list)      # accessions EDGAR lists that are new
    added: list[str] = field(default_factory=list)      # stored by this run
    chunks: int = 0
    error: str | None = None
    note: str | None = None


@dataclass
class RefreshReport:
    started: str
    companies: list[CompanyResult] = field(default_factory=list)
    dry_run: bool = False
    seconds: float = 0.0

    @property
    def failed(self) -> list[CompanyResult]:
        return [c for c in self.companies if c.error]

    @property
    def added(self) -> int:
        return sum(len(c.added) for c in self.companies)


def stored(conn: psycopg.Connection, ticker: str) -> tuple[set[str], str | None, set[str]]:
    """(accessions, newest filing date, CIKs) already held for the company."""
    rows = conn.execute("SELECT accession, filed::text, cik FROM filings WHERE ticker = %s", (ticker,)).fetchall()
    return {r[0] for r in rows}, max((r[1] for r in rows), default=None), {r[2] for r in rows}


def new_filings(listed: Sequence, have: set[str], newest: str | None, protected: set[str]) -> list:
    """Of EDGAR's listing (newest first), the filings to add, oldest first.

    New means not stored, and filed no earlier than the newest one stored, so
    years of history before the index began stay out. With nothing stored, the
    company starts from its latest 10-K, as `db.ingest --latest` does. The
    snapshot's filings are never offered, whatever the dates say.
    """
    if newest is None:
        tenk = next((f for f in listed if f.form == "10-K"), None)
        wanted = [f for f in listed if tenk is not None and f.filing_date >= tenk.filing_date]
    else:
        wanted = [f for f in listed if f.filing_date >= newest]
    return [f for f in reversed(wanted) if f.accession not in have and f.accession not in protected]


def refresh_company(conn: psycopg.Connection, client, ticker: str, protected: set[str], dry_run: bool,
                    embed: Callable[[list[str]], np.ndarray] | None, say: Callable[[str], None]) -> CompanyResult:
    result = CompanyResult(ticker)
    have, newest, ciks = stored(conn, ticker)
    listed = client.list_filings(ticker)
    if listed and ciks and listed[0].cik not in ciks:
        # A ticker can move to a new company record (NEO, 1.1: ExxonMobil in 2026).
        # Its new filings are stored under the new CIK; nothing older is fetched.
        result.note = f"EDGAR now lists {ticker} under CIK {listed[0].cik}; stored filings are under {sorted(ciks)}"
        log.warning("%s: %s", ticker, result.note)
    wanted = new_filings(listed, have, newest, protected)
    result.found = [f.accession for f in wanted]
    if dry_run or not wanted:
        return result
    sources = []
    for filing in wanted:
        say(f"{ticker}: downloading {filing.form} {filing.accession} (filed {filing.filing_date})")
        download = client.download(filing)
        sources.append(Source(download.record(), download.path))
    report = ingest(conn, sources, embed=embed, on_progress=say)
    stored_now = set(report.inserted) | set(report.replaced)
    result.added = [s.record["accession"] for s in sources if source_name(s.record) in stored_now]
    result.chunks = report.chunks
    return result


def refresh(conn: psycopg.Connection, tickers: Sequence[str] | None = None, client=None,
            snapshot: dict | None = None, dry_run: bool = False,
            embed: Callable[[list[str]], np.ndarray] | None = None,
            on_progress: Callable[[str], None] | None = None) -> RefreshReport:
    """Bring every tracked company up to date. `conn` needs pgvector registered
    and the schema migrated; a company that fails is recorded and skipped."""
    from evaluation import snapshot as snap
    from ingestion import edgar

    say = on_progress or (lambda _message: None)
    snapshot = snapshot if snapshot is not None else snap.load()
    protected = {f["accession"] for f in snapshot["filings"]}
    report = RefreshReport(started=datetime.now(timezone.utc).isoformat(timespec="seconds"), dry_run=dry_run)
    began = time.monotonic()
    # A client handed in is the caller's to close; one made here is closed here.
    with (nullcontext(client) if client is not None else edgar.EdgarClient()) as edgar_client:
        for ticker in tickers or config.TRACKED_TICKERS:
            ticker = edgar.normalise_ticker(ticker)
            try:
                result = refresh_company(conn, edgar_client, ticker, protected, dry_run, embed, say)
            except Exception as error:  # noqa: BLE001 - one company must not stop the others
                result = CompanyResult(ticker, error=f"{type(error).__name__}: {logs.redact(error)}")
                log.error("%s: refresh failed: %s", ticker, result.error)
                if not conn.autocommit:
                    conn.rollback()
            report.companies.append(result)
            log.info("%s: %d new, %d added%s", ticker, len(result.found), len(result.added),
                     f" ({result.error})" if result.error else "")
    report.seconds = time.monotonic() - began
    return report


def append_log(report: RefreshReport, path=LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {**asdict(report), "added_total": report.added, "failed": [c.ticker for c in report.failed]}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def main(argv: list[str] | None = None) -> int:
    from pgvector.psycopg import register_vector

    from db import connection, migrate

    parser = argparse.ArgumentParser(prog="python -m db.refresh", description=__doc__.split("\n\n")[0])
    parser.add_argument("--ticker", action="append", help="only these companies (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="list what would be added; store nothing")
    parser.add_argument("--test", action="store_true", help="the Neon test branch (TEST_DATABASE_URL)")
    args = parser.parse_args(argv)
    logs.setup()

    variable = connection.TEST if args.test else connection.LIVE
    try:
        with connection.connect(variable, register_vector=False) as conn:
            if not args.dry_run:
                applied = migrate.migrate(conn)
                if applied:
                    print(f"{variable}: applied {', '.join(applied)}")
            register_vector(conn)
            conn.autocommit = True
            report = refresh(conn, args.ticker, dry_run=args.dry_run, on_progress=lambda m: print(m, flush=True))
    except (migrate.MigrationError, connection.DatabaseNotConfigured) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not args.dry_run:
        append_log(report)
    for c in report.companies:
        status = f"FAILED: {c.error}" if c.error else (
            f"{len(c.found)} new" + ("" if args.dry_run else f", {len(c.added)} added, {c.chunks} chunks"))
        print(f"  {c.ticker:5} {status}" + (f"  [{', '.join(c.found)}]" if c.found else "")
              + (f"\n        note: {c.note}" if c.note else ""))
    print(f"{variable}: {'would add' if args.dry_run else 'added'} "
          f"{sum(len(c.found) for c in report.companies) if args.dry_run else report.added} filing(s) "
          f"in {report.seconds:.0f}s; {len(report.failed)} compan{'y' if len(report.failed) == 1 else 'ies'} failed")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
