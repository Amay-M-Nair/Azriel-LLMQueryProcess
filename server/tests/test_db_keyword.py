"""Keyword search inside Postgres, by lakebase_text (NEO D4): over the pinned snapshot alone, and over every chunk."""

import numpy as np
import pytest

from db import ingest
from db.keyword import LakebaseKeyword
from tests.test_db_ingest import fake_embed, make_source

pytestmark = pytest.mark.roadmap("2.6")
SNAPSHOT = {"version": 1, "filings": [{"accession": "a"}, {"accession": "b"}]}


# --- The snapshot's own table ----------------------------------------------------

@pytest.fixture(scope="module")
def pinned(neon_schema):
    with neon_schema("t26") as conn:
        conn.autocommit = True
        created = not conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'lakebase_text'").fetchone()
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        conn.execute("CREATE TABLE chunks (id bigint PRIMARY KEY, accession text, text text, kind text DEFAULT 'text')")
        conn.execute("INSERT INTO chunks VALUES (1, 'a', 'Total net sales increased'),"
                     " (2, 'a', 'Services revenue grew'), (3, 'b', 'Net sales by segment'),"
                     " (4, 'z', 'net sales net sales net sales')")                       # not in the snapshot
        conn.execute("INSERT INTO chunks VALUES (5, 'a', 'net sales | 478,834', 'table')")   # not searched
        try:
            yield LakebaseKeyword.for_snapshot(conn, SNAPSHOT, schema=schema)
        finally:
            if created:
                conn.execute("DROP EXTENSION IF EXISTS lakebase_text CASCADE")


def test_scores_are_positive_for_any_matching_word_and_zero_otherwise(pinned):
    scores = pinned.scores("net sales", [1, 2, 3])
    assert scores.dtype == np.float32 and scores[0] > 0 and scores[2] > 0 and scores[1] == 0
    assert pinned.scores("sale zzzunknown", [1])[0] > 0, "stemmed, and an unknown word does not stop the others"


@pytest.mark.parametrize("outside", [4, 5])
def test_it_holds_the_snapshots_text_alone(pinned, outside):
    with pytest.raises(LookupError, match="not in"):
        pinned.scores("net sales", [outside])


def test_its_table_is_rebuilt_when_the_chunks_change(pinned):
    conn = pinned.conn
    schema = conn.execute("SELECT current_schema()").fetchone()[0]
    assert pinned.scores("wearables", [2])[0] == 0
    conn.execute("UPDATE chunks SET text = 'Wearables revenue grew' WHERE id = 2")
    try:
        assert LakebaseKeyword.for_snapshot(conn, SNAPSHOT, schema=schema).scores("wearables", [2])[0] > 0
    finally:
        conn.execute("UPDATE chunks SET text = 'Services revenue grew' WHERE id = 2")
        LakebaseKeyword.for_snapshot(conn, SNAPSHOT, schema=schema)


# --- The live index, over every chunk (migration 003) -----------------------------

@pytest.fixture
def live(neon_migrated):
    neon_migrated.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    return neon_migrated


def test_ingest_keeps_the_live_statistics_exact_and_reindexes_only_a_change(live, tmp_path, monkeypatch):
    ingest.ingest(live, [make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3")], embed=fake_embed)
    later = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY",
                        content=b"<html><body><p>Services revenue and wearables grew; net sales rose.</p>"
                                b"<p>Net sales by segment and services margin.</p></body></html>")
    ingest.ingest(live, [later], embed=fake_embed)
    ids = [r[0] for r in live.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
    kept = LakebaseKeyword.live(live).scores("net sales services", ids)
    live.execute("CREATE INDEX fresh_bm25 ON chunks USING lakebase_bm25 (tsv)")
    try:
        fresh = LakebaseKeyword(live, "chunks", "fresh_bm25").scores("net sales services", ids)
    finally:
        live.execute("DROP INDEX fresh_bm25")
    assert np.allclose(kept, fresh, rtol=0, atol=1e-6), "added rows leave the statistics stale: ingest must reindex"

    calls = []
    monkeypatch.setattr(LakebaseKeyword, "reindex", classmethod(lambda cls, conn: calls.append(1)))
    ingest.ingest(live, [later], embed=fake_embed)
    assert calls == [], "nothing changed"
