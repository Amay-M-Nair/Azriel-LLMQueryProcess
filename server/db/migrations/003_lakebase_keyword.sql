-- NEO 2.6 (owner, 2026-11-29): the keyword half of hybrid search runs inside
-- Postgres, on Neon's lakebase_text (a BM25 index over a tsvector), in place
-- of the in-memory CompactBM25, which stays in the code as the fallback.
--
-- The tsvector is generated from the chunk's text with Postgres's English
-- configuration (stemming, its own stopwords), so ingest writes nothing new.
--
-- The index's statistics (document frequencies, average length) drift as rows
-- are added and removed after it is built, so db.ingest reindexes it whenever
-- it changes a filing. The evaluation does not read this index: it has its own
-- table over the pinned snapshot alone (db.keyword.LakebaseKeyword.for_snapshot).

CREATE EXTENSION IF NOT EXISTS lakebase_text WITH SCHEMA public;

ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX chunks_tsv_bm25 ON chunks USING lakebase_bm25 (tsv);
