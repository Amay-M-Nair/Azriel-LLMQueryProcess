-- ROADMAP 4.6: which embedding model each filing's chunk vectors came from.
--
-- Questions are embedded with config.EMBED_MODEL, and a vector from another
-- model lives in another space: the search would run and rank nonsense with
-- no error. So each filing records its model, the store refuses to search a
-- mix (db.store.check_embed_model), and `python -m db.ingest --reembed`
-- re-embeds a filing's chunks in place and updates this in the same
-- transaction. Every filing stored before 4.6 was embedded with MiniLM.

ALTER TABLE filings ADD COLUMN embed_model text NOT NULL DEFAULT 'sentence-transformers/all-MiniLM-L6-v2';
ALTER TABLE filings ALTER COLUMN embed_model DROP DEFAULT;
