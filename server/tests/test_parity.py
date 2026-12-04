"""The Postgres store equals the FAISS baseline (ROADMAP 2.6).

Done when: the parity row equals the baseline. `python -m evaluation.parity`
reran every answerable golden question through both stores and recorded the
comparison in evaluation/results/parity_report.json; the checks here hold that
record to the definition of parity in NEO (2.4, 2.6): FAISS reproduces the
baseline, every difference is explained, and the metrics are equal at the
Results table's precision with a paired difference that includes 0.

The lakebase_text keyword engine, measured beside it, is checked on the test
branch: scores by id, negated so larger is better, from a table that holds the
snapshot's chunks alone.
"""

import json

import numpy as np
import pytest

from evaluation.evaluate import RESULTS_DIR
from evaluation.parity import explain, pool_edge
from ingestion.chunker import Chunk

pytestmark = pytest.mark.roadmap("2.6")


def chunk(n: int) -> Chunk:
    return Chunk(text=f"t{n}", source="s", page=1, chunk_id=f"c{n}", start_word=0, end_word=1,
                 start_char=0, end_char=1, ticker="T", accession="a", form="10-K", fiscal_year=2025,
                 fiscal_period="FY")


TO_ID = {("a", f"c{n}"): n for n in range(1, 6)}


def hits(*ids):
    return [(chunk(i), 0.5) for i in ids]


# --- Explaining a difference (no database) ------------------------------------

def test_identical_lists_have_nothing_to_explain():
    result = explain(hits(1, 2, 3), hits(1, 2, 3), {}, {}, TO_ID, {})
    assert result == {"swapped": [], "only_in_one": [], "explained": True}


def test_a_swap_of_duplicate_text_is_explained():
    text = {1: "x", 2: "same", 3: "same"}
    rank = {1: 0.9, 2: 0.5, 3: 0.5}
    result = explain(hits(1, 2, 3), hits(1, 3, 2), rank, rank, TO_ID, text)
    assert [p["why"] for p in result["swapped"]] == ["duplicate"]
    assert result["explained"]


def test_a_swap_within_the_tolerance_is_a_near_tie():
    text = {1: "x", 2: "y"}
    result = explain(hits(1, 2), hits(2, 1), {1: 0.5, 2: 0.5 - 1e-7}, {1: 0.5 - 1e-7, 2: 0.5}, TO_ID, text)
    assert [p["why"] for p in result["swapped"]] == ["near_tie"]
    assert result["explained"]


def test_a_real_reordering_is_not_explained():
    text = {1: "x", 2: "y"}
    result = explain(hits(1, 2), hits(2, 1), {1: 0.9, 2: 0.5}, {1: 0.5, 2: 0.9}, TO_ID, text)
    assert not result["explained"]


def test_a_chunk_in_one_list_only_is_not_explained():
    result = explain(hits(1, 2), hits(1, 3), {1: 0.9, 2: 0.5}, {1: 0.9, 3: 0.5}, TO_ID, {1: "x", 2: "y", 3: "z"})
    assert result["only_in_one"] == [2, 3] and not result["explained"]


def test_a_pool_edge_is_explained_only_by_duplicates():
    assert pool_edge({1, 2}, {1, 3}, {1: "x", 2: "dup", 3: "dup"})["duplicates"]
    assert not pool_edge({1, 2}, {1, 3}, {1: "x", 2: "dup", 3: "other"})["duplicates"]


# --- The recorded run ---------------------------------------------------------

@pytest.fixture(scope="module")
def report():
    path = RESULTS_DIR / "parity_report.json"
    if not path.exists():
        pytest.skip("no parity run yet: python -m evaluation.parity  (from server/)")
    return json.loads(path.read_text(encoding="utf-8"))


def test_faiss_reproduces_the_baseline(report):
    assert report["faiss_reproduces_baseline"], "the comparison would be against something other than 1.8"
    assert report["baseline_top5_mismatch"] == []


def test_every_difference_is_explained(report):
    parity = report["parity"]
    assert parity["all_explained"], [d for d in parity["differences"] if not d["explained"]]
    assert set(parity["swaps_by_reason"]) <= {"duplicate", "near_tie"}


def test_the_parity_row_equals_the_baseline(report):
    parity = report["parity"]
    assert parity["metrics_equal_at_table_precision"]
    for metric, d in parity["paired_vs_faiss"]["all"].items():
        low, high = d["ci"]
        assert low <= 0 <= high, f"{metric}: Postgres differs from FAISS by more than resampling explains"
    row = json.loads((RESULTS_DIR / "parity.json").read_text(encoding="utf-8"))
    baseline = json.loads((RESULTS_DIR / "baseline.json").read_text(encoding="utf-8"))
    assert row["snapshot"] == baseline["snapshot"]
    for key in ("recall_at_5", "mrr", "ndcg_at_10"):
        assert round(row["metrics"][key]["value"], 3) == round(baseline["metrics"][key]["value"], 3)


# --- lakebase_text on the test branch -----------------------------------------

@pytest.fixture(scope="module")
def lakebase(neon_schema):
    from db.keyword import LakebaseKeyword

    with neon_schema("t26") as conn:
        conn.autocommit = True
        created = not conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'lakebase_text'").fetchone()
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        conn.execute("CREATE TABLE chunks (id bigint PRIMARY KEY, accession text, text text, kind text DEFAULT 'text')")
        conn.execute("INSERT INTO chunks VALUES (1, 'a', 'Total net sales increased'),"
                     " (2, 'a', 'Services revenue grew'), (3, 'b', 'Net sales by segment'),"
                     " (4, 'z', 'net sales net sales net sales')")   # not in the snapshot
        conn.execute("INSERT INTO chunks VALUES (5, 'a', 'net sales | 478,834', 'table')")   # not searched (4.2)
        try:
            yield LakebaseKeyword.for_snapshot(conn, {"version": 1, "filings": [{"accession": "a"},
                                                                                {"accession": "b"}]},
                                               schema=schema)
        finally:
            if created:
                conn.execute("DROP EXTENSION IF EXISTS lakebase_text CASCADE")


def test_lakebase_scores_are_positive_for_a_match_and_zero_otherwise(lakebase):
    scores = lakebase.scores("net sales", [1, 2, 3])
    assert scores.dtype == np.float32
    assert scores[0] > 0 and scores[2] > 0 and scores[1] == 0


def test_lakebase_matches_any_word_and_stems(lakebase):
    assert lakebase.scores("sale zzzunknown", [1])[0] > 0, "an unknown word must not stop the others matching"


def test_lakebase_holds_the_snapshot_alone(lakebase):
    assert len(lakebase) == 3
    with pytest.raises(LookupError, match="not in"):
        lakebase.scores("net sales", [4])
    assert lakebase.top("net sales", 10) == [3, 1] or lakebase.top("net sales", 10) == [1, 3]


def test_lakebase_rebuilds_its_table_when_the_chunks_change(lakebase):
    from db.keyword import LakebaseKeyword

    conn = lakebase.conn
    schema = conn.execute("SELECT current_schema()").fetchone()[0]
    snapshot = {"version": 1, "filings": [{"accession": "a"}, {"accession": "b"}]}
    assert lakebase.scores("wearables", [2])[0] == 0
    conn.execute("UPDATE chunks SET text = 'Wearables revenue grew' WHERE id = 2")   # a re-ingest with new text
    try:
        again = LakebaseKeyword.for_snapshot(conn, snapshot, schema=schema)
        assert again.scores("wearables", [2])[0] > 0, "the table still holds the old text"
        same = LakebaseKeyword.for_snapshot(conn, snapshot, schema=schema)
        assert same.scores("wearables", [2])[0] == again.scores("wearables", [2])[0]
    finally:
        conn.execute("UPDATE chunks SET text = 'Services revenue grew' WHERE id = 2")
        LakebaseKeyword.for_snapshot(conn, snapshot, schema=schema)


# --- The live index: lakebase_text over every chunk (migration 003) ------------

@pytest.fixture
def live(neon_migrated):
    neon_migrated.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    return neon_migrated


def stats_match_a_fresh_build(conn, query: str) -> bool:
    """The live index's scores against a copy of the index built now, from the same rows."""
    from db.keyword import LakebaseKeyword

    ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
    before = LakebaseKeyword.live(conn).scores(query, ids)
    conn.execute("CREATE INDEX fresh_bm25 ON chunks USING lakebase_bm25 (tsv)")
    try:
        fresh = LakebaseKeyword(conn, "chunks", "fresh_bm25").scores(query, ids)
    finally:
        conn.execute("DROP INDEX fresh_bm25")
    return bool(np.allclose(before, fresh, rtol=0, atol=1e-6))


def test_ingest_keeps_the_live_keyword_statistics_exact(live, tmp_path):
    from tests.test_db_ingest import fake_embed, make_source

    from db import ingest

    first = make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3")
    ingest.ingest(live, [first], embed=fake_embed)
    later = make_source(tmp_path, "0000320193-25-000079", "10-K", 2025, "FY", paragraphs=20,
                        content=b"<html><body><p>Services revenue and wearables grew; net sales rose.</p>"
                                b"<p>Net sales by segment and services margin.</p></body></html>")
    ingest.ingest(live, [later], embed=fake_embed)
    assert stats_match_a_fresh_build(live, "net sales services"), \
        "added rows left the BM25 statistics stale: ingest must reindex"


def test_an_ingest_that_changes_nothing_does_not_reindex(live, tmp_path, monkeypatch):
    from tests.test_db_ingest import fake_embed, make_source

    from db import ingest
    from db.keyword import LakebaseKeyword

    source = make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3")
    ingest.ingest(live, [source], embed=fake_embed)
    calls = []
    monkeypatch.setattr(LakebaseKeyword, "reindex", classmethod(lambda cls, conn: calls.append(1)))
    ingest.ingest(live, [source], embed=fake_embed)
    assert calls == []


def test_the_service_searches_with_the_configured_engine(monkeypatch):
    from api.services import Services, lend
    from db.keyword import KeywordIndex, LakebaseKeyword
    from utils import config

    services = Services(lambda: lend(None), provider=None, keyword=KeywordIndex([1], ["cash"]))
    monkeypatch.setattr(config, "KEYWORD_ENGINE", "lakebase")
    assert isinstance(services.store(object()).keyword, LakebaseKeyword)
    monkeypatch.setattr(config, "KEYWORD_ENGINE", "bm25")
    assert isinstance(services.store(object()).keyword, KeywordIndex), "the fallback"


def test_lakebase_is_the_default_engine():
    from utils import config

    assert config.KEYWORD_ENGINE == "lakebase"
