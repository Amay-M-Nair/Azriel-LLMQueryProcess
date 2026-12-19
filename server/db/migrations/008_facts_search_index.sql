-- 007's stored `search` column held a copy of every fact's words in the table (about 45 MB of Neon's 512),
-- and an index on the same expression serves the search as well. So the column goes and the index stays,
-- built on the expression `backend/facts.py` matches and ranks with (`facts.SEARCH`, kept the same).

DROP INDEX IF EXISTS facts_search;
ALTER TABLE facts DROP COLUMN IF EXISTS search;

CREATE INDEX facts_search ON facts USING gin ((
    to_tsvector('english',
        label || ' ' ||
        regexp_replace(split_part(concept, ':', 2), '([a-z0-9])([A-Z])', '\1 \2', 'g') || ' ' ||
        regexp_replace(translate(dimensions, '=;', '  '), '([a-z0-9])([A-Z])', '\1 \2', 'g'))
));
