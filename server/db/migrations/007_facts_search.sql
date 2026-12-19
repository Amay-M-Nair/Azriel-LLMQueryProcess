-- NEO P6, rewritten in 7.3: one text-search vector for each fact, stored and indexed.
--
-- The fact search (backend/facts.py) matches and ranks on the same words: the row
-- label, the concept read as words ("RevenueFromContract..." as "Revenue From Contract
-- ...") and the segment's axis and member ("ProductOrServiceAxis=IPhoneMember" as
-- "Product Or Service Axis IPhone Member"). Before this the two were computed in each
-- query, differently, and a fact found only by its concept ranked last.

ALTER TABLE facts ADD COLUMN search tsvector GENERATED ALWAYS AS (
    to_tsvector('english',
        label || ' ' ||
        regexp_replace(split_part(concept, ':', 2), '([a-z0-9])([A-Z])', '\1 \2', 'g') || ' ' ||
        regexp_replace(translate(dimensions, '=;', '  '), '([a-z0-9])([A-Z])', '\1 \2', 'g'))
) STORED;

CREATE INDEX facts_search ON facts USING gin (search);
