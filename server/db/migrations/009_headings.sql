-- NEO, Phase 9: the headings of each filing (ingestion/headings.py).
--
-- One row per heading: where it is in the filing's text (the offsets `chunks` and `tables` use) and the path of
-- headings that leads to it ("CONSUMER & COMMUNITY BANKING > Selected income statement data"). A passage sits under
-- the last heading at or before its start, so a segment's figure is never read as the whole company's.

CREATE TABLE headings (
    accession    text     NOT NULL REFERENCES filings ON DELETE CASCADE,
    start_char   integer  NOT NULL,
    path         text     NOT NULL,
    PRIMARY KEY (accession, start_char)
);
