"""Keyword search held in memory, small enough for a 512 MB server (ROADMAP 2.3).

`vectorstore.keyword.BM25` keeps one Python tuple per (word, chunk) pair. Over
the snapshot's 31,119 chunks that is 2 million tuples and about 290 MB, four
times the ~75 MB of headroom 0.7 left. `CompactBM25` keeps the same numbers in
flat numpy arrays (about a tenth of the size) and computes the same scores,
bit for bit: the same tokenizer, the same idf, and the same float32
operations in the same order, only applied to arrays instead of one posting at
a time. `tests/test_db_keyword.py` checks the equality on the real chunks.

`KeywordIndex` puts database ids on it, and `KeywordIndex.load` builds it from
Postgres at startup, reading chunks in batches so all their text is never in
memory at once. `KeywordIndex.cached` keeps a copy on disk and rebuilds it only
when the chunks change: from far away, downloading 31k texts takes minutes.
"""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import psycopg

from utils import config, logs
from vectorstore.keyword import B, K1, tokenize

log = logs.get(__name__)

CACHE_FORMAT = 1   # bump when the arrays saved by KeywordIndex.save change


def _view(values: array, dtype) -> np.ndarray:
    """A numpy view of an `array.array`, without copying it."""
    return np.frombuffer(values, dtype=dtype) if len(values) else np.zeros(0, dtype=dtype)


class CompactBM25:
    """`BM25` with its postings in compressed-sparse-row form:
    `docs[starts[t]:starts[t + 1]]` are the chunks containing term t, and
    `freqs` the same slice's term counts."""

    def __init__(self, documents: Iterable[str]):
        vocabulary: dict[str, int] = {}
        doc_of, term_of, freq_of = array("i"), array("i"), array("i")
        lengths = array("f")
        for index, text in enumerate(documents):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for word, freq in Counter(tokens).items():
                doc_of.append(index)
                term_of.append(vocabulary.setdefault(word, len(vocabulary)))
                freq_of.append(freq)

        self.vocabulary = vocabulary
        self.count = len(lengths)
        self.lengths = np.array(lengths, dtype=np.float32)
        # The same expression BM25 uses, on the same float32 array in the same
        # order, so the mean (and every score built on it) is identical.
        self.avg_length = float(self.lengths.mean()) if self.count else 0.0

        # Regroup the postings by term. Each source array goes as soon as it
        # has been used: at full size each is 8 MB and the sort order 16 MB,
        # and a server with little headroom pays for the peak, not the result.
        terms = _view(term_of, np.int32)
        del term_of
        df = np.bincount(terms, minlength=len(vocabulary))
        order = np.argsort(terms, kind="stable")   # stable: chunks stay in index order per term
        del terms
        docs = _view(doc_of, np.int32)
        del doc_of
        self.docs = docs[order]
        del docs
        freqs = _view(freq_of, np.int32)
        del freq_of
        self.freqs = freqs[order]
        del freqs, order
        self.starts = np.concatenate(([0], np.cumsum(df))).astype(np.int64)
        # Python floats from math.log, exactly as BM25 computes them.
        self.idf = np.array(
            [math.log(1 + (self.count - n + 0.5) / (n + 0.5)) for n in df.tolist()], dtype=np.float64)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score for every document, in index order: `BM25.scores`, exactly.

        Each step mirrors BM25's scalar arithmetic under NumPy 2's rules, where
        a Python number meeting a float32 takes float32's type:
        - `lengths[i] / avg`, `B * x`, `(1 - B) + ...`, `K1 * norm` and
          `freq + ...` are float32 operations;
        - `idf * (freq * (K1 + 1))` is computed in double, then rounded to
          float32 when it meets the float32 denominator;
        - the division and the running sum are float32.
        Each chunk appears once per term, so `result[docs] += ...` adds once.
        """
        result = np.zeros(self.count, dtype=np.float32)
        if not self.count:
            return result
        avg = np.float32(self.avg_length or 1)
        for word in tokenize(query):
            term = self.vocabulary.get(word)
            if term is None:
                continue
            span = slice(self.starts[term], self.starts[term + 1])
            docs, freqs = self.docs[span], self.freqs[span]
            norm = np.float32(1 - B) + np.float32(B) * (self.lengths[docs] / avg)
            denominator = freqs.astype(np.float32) + np.float32(K1) * norm
            numerator = (float(self.idf[term]) * (freqs.astype(np.float64) * (K1 + 1))).astype(np.float32)
            result[docs] += numerator / denominator
        return result

    def nbytes(self) -> int:
        """Memory held by the index: the arrays plus an estimate of the
        vocabulary dict (its table, keys and int values)."""
        import sys

        arrays = sum(a.nbytes for a in (self.lengths, self.docs, self.freqs, self.starts, self.idf))
        words = sys.getsizeof(self.vocabulary) + sum(sys.getsizeof(w) + 28 for w in self.vocabulary)
        return arrays + words


class KeywordIndex:
    """BM25 over a fixed set of chunks, addressed by their database ids.

    BM25's statistics (document frequencies, average length) come from the
    whole set, so scores depend on which chunks are in it, never on a search's
    filters: the same as the FAISS store, which scores against everything.
    """

    def __init__(self, ids: Sequence[int], texts: Iterable[str]):
        self.bm25 = CompactBM25(texts)
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) != self.bm25.count:
            raise ValueError(f"{len(ids)} ids but {self.bm25.count} texts")
        # Sorted ids and a binary search instead of a dict: 31k dict entries
        # cost ~3 MB, these two arrays ~0.5 MB.
        self._order = np.argsort(ids, kind="stable")
        self._sorted = ids[self._order]

    @classmethod
    def load(cls, conn: psycopg.Connection, scope=None, batch: int = 5000) -> KeywordIndex:
        """Build from the chunks in Postgres (within `scope`, a `db.store.Filters`),
        reading `batch` rows at a time by id, so the texts stream through."""
        from db.store import where

        clause, params = where(scope)
        ids = array("q")

        def texts() -> Iterator[str]:
            last = 0
            while True:
                rows = conn.execute(
                    f"SELECT id, text FROM chunks{clause}{' AND' if clause else ' WHERE'} id > %s"
                    " ORDER BY id LIMIT %s", [*params, last, batch],
                ).fetchall()
                for chunk_id, text in rows:
                    ids.append(chunk_id)
                    yield text
                if len(rows) < batch:
                    return
                last = rows[-1][0]

        bm25 = CompactBM25(texts())
        index = cls.__new__(cls)
        index.bm25 = bm25
        sorted_ids = np.array(ids, dtype=np.int64)   # ORDER BY id: already ascending
        index._order = np.arange(len(sorted_ids))
        index._sorted = sorted_ids
        return index

    def __len__(self) -> int:
        return self.bm25.count

    def positions(self, ids: Sequence[int]) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        at = np.searchsorted(self._sorted, ids)
        found = at < len(self._sorted)
        found[found] = self._sorted[at[found]] == ids[found]
        if not found.all():
            # A chunk added since this index was built. Scoring it 0 would
            # quietly rank it below everything; better to say so.
            raise LookupError(f"chunk id {int(ids[~found][0])} is not in the keyword index; "
                              "it was built before that chunk was added. Rebuild it.")
        return self._order[at]

    def scores(self, query: str, ids: Sequence[int]) -> np.ndarray:
        return self.bm25.scores(query)[self.positions(ids)]

    def nbytes(self) -> int:
        return self.bm25.nbytes() + self._order.nbytes + self._sorted.nbytes

    # --- A copy on disk, so a start-up need not download every chunk ----------

    def save(self, path: Path, fingerprint: dict) -> None:
        """The index's arrays and the fingerprint of the chunks it was built from."""
        b = self.bm25
        words = "\n".join(sorted(b.vocabulary, key=b.vocabulary.__getitem__)).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, docs=b.docs, freqs=b.freqs, starts=b.starts, idf=b.idf, lengths=b.lengths,
                 avg_length=np.float64(b.avg_length), order=self._order, sorted_ids=self._sorted,
                 words=np.frombuffer(words, dtype=np.uint8),
                 fingerprint=np.frombuffer(json.dumps(fingerprint, sort_keys=True).encode(), dtype=np.uint8))
        tmp.replace(path)     # never a half-written cache

    @classmethod
    def from_file(cls, path: Path) -> tuple[KeywordIndex, dict]:
        with np.load(path) as f:
            b = CompactBM25.__new__(CompactBM25)
            b.docs, b.freqs, b.starts, b.idf, b.lengths = f["docs"], f["freqs"], f["starts"], f["idf"], f["lengths"]
            b.avg_length = float(f["avg_length"])
            b.count = len(b.lengths)
            words = f["words"].tobytes().decode("utf-8")
            b.vocabulary = {w: n for n, w in enumerate(words.split("\n"))} if words else {}
            index = cls.__new__(cls)
            index.bm25, index._order, index._sorted = b, f["order"], f["sorted_ids"]
            fingerprint = json.loads(f["fingerprint"].tobytes().decode())
        return index, fingerprint

    @classmethod
    def cached(cls, conn: psycopg.Connection, scope=None, cache_dir: Path | None = None) -> tuple[KeywordIndex, bool]:
        """The index from the disk cache when it still matches the database's
        chunks, otherwise built from Postgres and cached. Returns (index, came
        from the cache). One cheap query decides; the texts are only
        downloaded when the chunks changed."""
        from utils import config

        current = fingerprint(conn, scope)
        name = hashlib.sha256(json.dumps({k: current[k] for k in ("database", "scope")}, sort_keys=True)
                              .encode()).hexdigest()[:16]
        path = Path(cache_dir or config.KEYWORD_CACHE_DIR) / f"{name}.npz"
        if path.exists():
            try:
                index, saved = cls.from_file(path)
                if saved == current:
                    return index, True
            except (OSError, ValueError, KeyError) as error:
                log.warning("keyword cache %s unreadable (%s); rebuilding", path.name, error)
        index = cls.load(conn, scope)
        index.save(path, current)
        return index, False


def fingerprint(conn: psycopg.Connection, scope=None) -> dict:
    """What the keyword index depends on: which database, which chunks.
    Ingest only inserts and deletes whole filings, so count, highest id and
    total words change whenever the chunks do."""
    from db.store import where

    clause, params = where(scope)
    count, top, words = conn.execute(
        f"SELECT count(*), coalesce(max(id), 0), coalesce(sum(words), 0) FROM chunks{clause}", params).fetchone()
    return {"format": CACHE_FORMAT, "database": f"{conn.info.host}/{conn.info.dbname}",
            "scope": [clause, [list(p) for p in params]], "count": count, "max_id": top, "words": int(words)}


# --- Keyword search inside Postgres: lakebase_text (NEO, 2.6) -----------------

class LakebaseKeyword:
    """Keyword scores from a `lakebase_bm25` index, in place of a KeywordIndex.

    The same interface (`scores(query, ids)`), so `PgVectorStore` blends it
    exactly as it blends CompactBM25. Neon's BM25 scores are negative, lower
    being better; they are negated here, so a stronger match is a larger
    number and a chunk with no match scores 0, as in ours.

    It tokenizes with Postgres's English text search (stemming, its own
    stopwords), so it is its own Results row, never parity.
    """

    SCHEMA = "eval_kw"
    LIVE_INDEX = "chunks_tsv_bm25"   # migration 003, over every chunk in the live index

    def __init__(self, conn: psycopg.Connection, table: str, index: str):
        self.conn, self.table, self.index = conn, table, index

    @classmethod
    def live(cls, conn: psycopg.Connection) -> LakebaseKeyword:
        """Over every chunk in `chunks` (what the service searches), on the
        connection's search path."""
        return cls(conn, "chunks", cls.LIVE_INDEX)

    @classmethod
    def reindex(cls, conn: psycopg.Connection) -> None:
        """Rebuild the live index's statistics, which drift as filings are
        added or replaced after it was built (checked on Neon, 2026-11-29)."""
        if conn.execute("SELECT to_regclass(%s)", [cls.LIVE_INDEX]).fetchone()[0] is not None:
            conn.execute(f"REINDEX INDEX {cls.LIVE_INDEX}")
            log.info("lakebase: reindexed %s", cls.LIVE_INDEX)

    @classmethod
    def for_snapshot(cls, conn: psycopg.Connection, snapshot: dict, schema: str = SCHEMA,
                     kinds: Sequence[str] | None = None) -> LakebaseKeyword:
        """Over the pinned snapshot's chunks alone, in a table of their own.

        BM25's statistics (document frequencies, average length) come from
        every row its index covers. An index over all of `chunks` would shift
        the evaluation's scores as soon as the refresh job (2.7) adds filings,
        so the evaluation gets its own table, one per snapshot version.

        The table is stamped with what it was built from (the chunks' ids and
        a hash of their text, computed inside Postgres) and rebuilt when that
        changes: re-chunking or a new parser (4.1, 4.4, 4.6) re-ingests the
        same filings with new text. It copies from `chunks` on the
        connection's search path (tests use a throwaway schema, which then
        holds the table too).
        """
        from psycopg import sql

        kinds = list(config.SEARCH_KINDS if kinds is None else kinds)
        # Text alone keeps the table's old name: it holds the same rows as before 4.2.
        table = f"snapshot_v{snapshot['version']}" + ("" if kinds == ["text"] else "_" + "_".join(kinds))
        index = f"{table}_bm25"
        accessions = [f["accession"] for f in snapshot["filings"]]
        conn.execute("CREATE EXTENSION IF NOT EXISTS lakebase_text")
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        name = sql.Identifier(schema, table)
        count, top, digest = conn.execute(
            "SELECT count(*), coalesce(max(id), 0), md5(coalesce(string_agg(id || ':' || md5(text), ',' ORDER BY id), ''))"
            " FROM chunks WHERE accession = ANY(%s) AND kind = ANY(%s)", [accessions, kinds]).fetchone()
        stamp = json.dumps({"chunks": count, "max_id": top, "text_md5": digest}, sort_keys=True)
        built = conn.execute("SELECT obj_description(to_regclass(%s), 'pg_class')",
                             [f'"{schema}".{table}']).fetchone()[0]
        has_index = conn.execute("SELECT to_regclass(%s)", [f'"{schema}".{index}']).fetchone()[0] is not None
        if built != stamp or not has_index:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(name))
            conn.execute(sql.SQL(
                "CREATE TABLE {} AS SELECT id, to_tsvector('english', text) AS tsv FROM chunks"
                " WHERE accession = ANY({}) AND kind = ANY({})").format(name, sql.Literal(accessions), sql.Literal(kinds)))
            conn.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY (id)").format(name))
            # Built after loading, so the statistics are those of the full table.
            conn.execute(sql.SQL("CREATE INDEX {} ON {} USING lakebase_bm25 (tsv)")
                         .format(sql.Identifier(index), name))
            conn.execute(sql.SQL("COMMENT ON TABLE {} IS {}").format(name, sql.Literal(stamp)))
            log.info("lakebase: built %s.%s from %d chunks", schema, index, count)
        return cls(conn, name.as_string(conn), f'"{schema}".{index}')

    def __len__(self) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def scores(self, query: str, ids: Sequence[int]) -> np.ndarray:
        ids = [int(i) for i in ids]
        rows = self.conn.execute(
            f"SELECT id, tsv <@> to_bm25query(to_tsvector('english', %s), %s) FROM {self.table}"
            " WHERE id = ANY(%s)", [query, self.index, ids]).fetchall()
        found = {i: -(s or 0.0) for i, s in rows}
        if len(found) != len(ids):
            missing = next(i for i in ids if i not in found)
            raise LookupError(f"chunk id {missing} is not in {self.table}")
        return np.array([found[i] for i in ids], dtype=np.float32)

    def top(self, query: str, k: int) -> list[int]:
        """Keyword search alone: the k best matches, through the index."""
        return [r[0] for r in self.conn.execute(
            f"SELECT id FROM (SELECT id, tsv <@> to_bm25query(to_tsvector('english', %s), %s) AS score"
            f" FROM {self.table}) AS scored WHERE score < 0 ORDER BY score, id LIMIT %s",
            [query, self.index, k]).fetchall()]
