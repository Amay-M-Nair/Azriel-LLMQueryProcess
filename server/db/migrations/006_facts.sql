-- NEO P6 (built in 7.3): the XBRL facts of each filing.
--
-- Every filing in the snapshot is inline XBRL: each figure is tagged where it is
-- printed, with the period it is for (exact dates), its unit, and the segment it
-- is about. One row per fact, once each (ingestion/facts.py). The value is in its
-- own unit (478,834 million is 478834000000), signed. `label` is the table row the
-- fact is printed in, or the concept read as words when it is not in a table.
-- `duration` is 3M, 6M, 9M or FY when the period is about that long.

CREATE TABLE facts (
    id           bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    accession    text             NOT NULL REFERENCES filings ON DELETE CASCADE,
    concept      text             NOT NULL,
    label        text             NOT NULL,
    period_start date,
    period_end   date             NOT NULL,
    duration     text,
    unit         text             NOT NULL,
    value        double precision NOT NULL,
    decimals     smallint,
    dimensions   text             NOT NULL DEFAULT '',
    in_table     boolean          NOT NULL
);

CREATE INDEX facts_accession ON facts (accession);
