"""The filing refresh (ROADMAP 2.7).

Done when: a recorded-response test with one new filing inserts exactly that
filing, and a second run inserts nothing. EDGAR is the recorded stand-in from
the 1.1 tests (tests/fixtures/edgar: Northwind Instruments, NWND, fictional);
the database is a throwaway schema on the Neon test branch; the embedder is a
stand-in, so no model loads.
"""

import json

import httpx
import pytest

from db import refresh
from db.ingest import Source, ingest
from ingestion.edgar import EdgarClient, Throttle
from tests.test_db_ingest import fake_embed
from tests.test_edgar import AGENT, Edgar

pytestmark = pytest.mark.roadmap("2.7")

NWND = {   # NWND's 10-K and 10-Q filings in the recorded listing, oldest first
    "10-K FY2025": "0001234567-25-000051",
    "10-Q Q1 2026": "0001234567-26-000004",
    "10-Q Q2 2026": "0001234567-26-000012",
    "10-Q Q3 2026": "0001234567-26-000031",
}
NO_SNAPSHOT = {"filings": []}


@pytest.fixture
def sec():
    return Edgar()


@pytest.fixture
def client(sec, tmp_path):
    with EdgarClient(agent=AGENT, cache_dir=tmp_path, transport=httpx.MockTransport(sec.handler),
                     throttle=Throttle(1000, sleep=lambda s: None), sleep=lambda s: None) as c:
        yield c


@pytest.fixture
def db(neon_migrated):
    neon_migrated.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    return neon_migrated


def store(db, client, *names, cik=None):
    """Put some of NWND's filings in the database first, as an earlier run would have."""
    listed = {f.accession: f for f in client.list_filings("NWND")}
    sources = []
    for name in names:
        download = client.download(listed[NWND[name]])
        record = download.record()
        if cik:
            record["cik"] = cik
        sources.append(Source(record, download.path))
    ingest(db, sources, embed=fake_embed)


def accessions(db) -> list[str]:
    return [r[0] for r in db.execute("SELECT accession FROM filings ORDER BY filed").fetchall()]


def run(db, client, **kwargs):
    return refresh.refresh(db, kwargs.pop("tickers", ["NWND"]), client=client,
                           snapshot=kwargs.pop("snapshot", NO_SNAPSHOT), embed=fake_embed, **kwargs)


def test_one_new_filing_is_inserted_and_a_second_run_inserts_nothing(db, client):
    store(db, client, "10-K FY2025", "10-Q Q1 2026", "10-Q Q2 2026")
    first = run(db, client)
    assert [c.added for c in first.companies] == [[NWND["10-Q Q3 2026"]]]
    assert first.companies[0].found == [NWND["10-Q Q3 2026"]] and first.companies[0].chunks > 0
    assert accessions(db) == list(NWND.values())
    assert db.execute("SELECT count(*) FROM chunks WHERE accession = %s",
                      (NWND["10-Q Q3 2026"],)).fetchone()[0] == first.companies[0].chunks

    second = run(db, client)
    assert not second.failed, second.failed
    assert second.companies[0].found == [] and second.added == 0
    assert accessions(db) == list(NWND.values())


def test_history_before_the_newest_stored_filing_is_not_pulled_in(db, client):
    store(db, client, "10-Q Q2 2026")
    report = run(db, client)
    assert not report.failed, report.failed
    assert report.companies[0].added == [NWND["10-Q Q3 2026"]], "the 10-K and Q1 predate what the index holds"


def test_a_company_with_nothing_stored_starts_from_its_latest_10k(db, client):
    report = run(db, client)
    assert not report.failed, report.failed
    assert report.companies[0].added == list(NWND.values())   # the 10-K, then each 10-Q filed since, in filing order


def test_the_snapshot_is_never_touched(db, client):
    store(db, client, "10-K FY2025", "10-Q Q1 2026")
    pinned = {"filings": [{"accession": NWND["10-Q Q2 2026"]}]}   # say Q2 were pinned but missing
    result = run(db, client, snapshot=pinned).companies[0]
    assert NWND["10-Q Q2 2026"] not in result.found
    assert result.added == [NWND["10-Q Q3 2026"]]


def test_a_failing_company_does_not_stop_the_others(db, client):
    store(db, client, "10-K FY2025", "10-Q Q1 2026", "10-Q Q2 2026")
    report = run(db, client, tickers=["EXH-B", "NWND"])   # EXH-B's submissions are not recorded: a 404
    failed, ok = report.companies
    assert failed.ticker == "EXH-B" and failed.error and not failed.added
    assert ok.added == [NWND["10-Q Q3 2026"]]
    assert [c.ticker for c in report.failed] == ["EXH-B"]


def test_a_dry_run_lists_and_stores_nothing(db, client, sec):
    store(db, client, "10-K FY2025", "10-Q Q1 2026", "10-Q Q2 2026")
    downloads = len([u for u in sec.urls() if "/Archives/" in u])
    result = run(db, client, dry_run=True).companies[0]
    assert result.found == [NWND["10-Q Q3 2026"]] and result.added == []
    assert len([u for u in sec.urls() if "/Archives/" in u]) == downloads, "nothing downloaded"
    assert NWND["10-Q Q3 2026"] not in accessions(db)


def test_a_ticker_that_moved_to_a_new_cik_is_noted(db, client):
    store(db, client, "10-K FY2025", cik="0000000042")
    result = run(db, client).companies[0]
    assert "CIK 0001234567" in result.note and "0000000042" in result.note
    assert result.added == [NWND["10-Q Q1 2026"], NWND["10-Q Q2 2026"], NWND["10-Q Q3 2026"]]


def test_each_run_is_logged(db, client, tmp_path):
    store(db, client, "10-K FY2025", "10-Q Q1 2026", "10-Q Q2 2026")
    path = tmp_path / "refresh_log.jsonl"
    refresh.append_log(run(db, client, tickers=["EXH-B", "NWND"]), path)
    refresh.append_log(run(db, client), path)
    first, second = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert first["added_total"] == 1 and first["failed"] == ["EXH-B"]
    assert [c["found"] for c in first["companies"]] == [[], [NWND["10-Q Q3 2026"]]]
    assert second["added_total"] == 0 and second["failed"] == []


def test_new_filings_keeps_only_what_is_new_and_recent():
    class F:
        def __init__(self, accession, filed, form="10-Q"):
            self.accession, self.filing_date, self.form = accession, filed, form

    listed = [F("d", "2026-07-31"), F("c", "2026-05-01"), F("b", "2026-01-30"), F("a", "2025-11-01", "10-K")]
    assert [f.accession for f in refresh.new_filings(listed, {"c"}, "2026-05-01", set())] == ["d"]
    assert [f.accession for f in refresh.new_filings(listed, set(), None, set())] == ["a", "b", "c", "d"]
    assert [f.accession for f in refresh.new_filings(listed, set(), None, {"b"})] == ["a", "c", "d"]
    assert refresh.new_filings([F("x", "2026-01-01")], set(), None, set()) == [], "no 10-K yet: nothing"
