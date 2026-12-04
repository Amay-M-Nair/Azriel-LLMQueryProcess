-- ROADMAP 4.2: tables extracted from filings, stored as structured data.
--
-- `tables` was created empty in 001. Each row is one data table of a filing:
-- its place among the filing's tables (`idx`), its section (4.1), its caption,
-- the stretch of the filing's text it occupies (offsets as in `chunks`, -1 when
-- it could not be placed) and the table itself as JSONB: header rows, and each
-- row's label, cells as printed and values as numbers (ingestion/tables.py).
--
-- Table chunks go in `chunks` with kind = 'table'. Search reads only the kinds
-- in config.SEARCH_KINDS, so this changes no search until they are adopted.

ALTER TABLE tables ADD COLUMN idx integer NOT NULL;
ALTER TABLE tables ADD CONSTRAINT tables_accession_idx UNIQUE (accession, idx);
ALTER TABLE tables ADD CHECK ((start_char = -1 AND end_char = -1) OR (0 <= start_char AND start_char < end_char));

CREATE INDEX chunks_kind ON chunks (kind);
