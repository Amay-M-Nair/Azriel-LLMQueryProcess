"""Search over the chunks in Postgres (ROADMAP 2.2).

`PgVectorStore` answers the questions the pipeline asks of the FAISS
`VectorStore` - `len(store)`, `store.sources`, `store.total_words` and
`store.search(...)` - with the same answers, plus filters by company, form,
fiscal year, fiscal period, section and filing.

Search is an exact scan (no vector index), and ranks by inner product
(`<#>`), the metric FAISS's `IndexFlatIP` uses. The vectors are unit length, so
it equals the cosine similarity, without the division `<=>` would add. Ties are
broken by row id, which is ingest order: the order FAISS holds the chunks in.

The keyword half of hybrid search is a `KeywordIndex` (db/keyword.py), BM25
over the same chunks, kept in memory and loaded from Postgres at startup, or
lakebase_text inside Postgres (NEO D4). The two signals are fused one of two
ways (`config.HYBRID_FUSION`):
- "blend", the FAISS store's weighted blend, line for line;
  `tests/test_db_store.py` runs both stores over the same chunks and checks
  they return the same thing.
- "rrf", reciprocal rank fusion (ROADMAP 4.5): each chunk scores
  1/(K + its rank by meaning) + 1/(K + its rank by keywords), so only the
  order of each list counts, never the size of its scores.

Two kinds of filter:
- `scope`, fixed for the store's lifetime, limits everything it reports. The
  evaluation scopes to the pinned snapshot's filings, so filings the refresh
  job (2.7) adds to the live index never move a score.
- `filters`, per search, narrows further (4.3 fills them from the question).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Sequence

import numpy as np
import psycopg

from ingestion.chunker import Chunk
from utils import config
from db.keyword import KeywordIndex  # noqa: F401  (re-exported: db.store.KeywordIndex)

# What a Chunk is rebuilt from, in order.
CHUNK_COLUMNS = ("id, chunk_id, accession, ticker, form, fiscal_year, fiscal_period, page,"
                 " start_char, end_char, start_word, end_word, text, section, kind")


@dataclass(frozen=True)
class Filters:
    """Each field, when not empty, keeps only chunks whose value is one of
    those listed; the fields combine with AND.

    Lists rather than single values, because some questions span filings: a
    Q4 question needs that year's 10-K and its Q3 10-Q (fiscal_years=(2025,),
    fiscal_periods=("FY", "Q3")), a year-over-year one two fiscal years.
    """

    tickers: tuple[str, ...] = ()
    forms: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    fiscal_periods: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    accessions: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()            # "text", "table" (4.2)

    COLUMNS = {"tickers": "ticker", "forms": "form", "fiscal_years": "fiscal_year",
               "fiscal_periods": "fiscal_period", "sections": "section", "accessions": "accession",
               "kinds": "kind"}

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (str, int)):
                raise TypeError(f"Filters.{f.name} takes a list of values, not one: {value!r}")
            object.__setattr__(self, f.name, tuple(value))

    @classmethod
    def snapshot(cls, snapshot: dict) -> Filters:
        """Exactly the pinned snapshot's filings."""
        return cls(accessions=tuple(f["accession"] for f in snapshot["filings"]))

    def clauses(self) -> tuple[list[str], list]:
        """SQL conditions and their parameters. `= ANY(list)` never matches a
        NULL, so a section filter leaves out chunks with no section yet."""
        sql, params = [], []
        for name, column in self.COLUMNS.items():
            values = getattr(self, name)
            if values:
                sql.append(f"{column} = ANY(%s)")
                params.append(list(values))
        return sql, params

    def __bool__(self) -> bool:
        return any(getattr(self, name) for name in self.COLUMNS)


def where(*filters: Filters | None) -> tuple[str, list]:
    sql, params = [], []
    for f in filters:
        if f:
            s, p = f.clauses()
            sql += s
            params += p
    return (" WHERE " + " AND ".join(sql) if sql else ""), params


class PgVectorStore:
    def __init__(self, conn: psycopg.Connection, scope: Filters | None = None,
                 keyword: KeywordIndex | None = None, kinds: Sequence[str] | None = None,
                 fusion: str | None = None):
        """`conn` must have pgvector's types registered (`db.connection.connect`
        does that). Without `keyword`, search ranks by meaning alone.

        `fusion` ("blend" or "rrf") is how the two halves of a hybrid search
        combine; by default `config.HYBRID_FUSION`, read at each search.

        The store holds only chunks of `kinds` (default `config.SEARCH_KINDS`),
        unless `scope` names kinds itself: from 4.2 Neon also holds table
        chunks, which search leaves out until they are adopted (NEO, 4.2)."""
        self.conn = conn
        scope = scope or Filters()
        if not scope.kinds:
            scope = replace(scope, kinds=tuple(config.SEARCH_KINDS if kinds is None else kinds))
        self.scope = scope
        self.keyword = keyword
        if fusion is not None and fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {sorted(FUSIONS)}, not {fusion!r}")
        self.fusion = fusion
        self._counts: dict[Filters, int] = {}
        self._filings: list[tuple] | None = None

    # --- What the pipeline reads -------------------------------------------

    def count(self, filters: Filters | None = None) -> int:
        """Chunks in scope that pass `filters`. Cached per filter: the store
        reads an index that ingest writes, and is rebuilt after an ingest."""
        key = filters or Filters()
        if key not in self._counts:
            clause, params = where(self.scope, key)
            self._counts[key] = self.conn.execute(f"SELECT count(*) FROM chunks{clause}", params).fetchone()[0]
        return self._counts[key]

    def __len__(self) -> int:
        return self.count()

    @property
    def sources(self) -> list[str]:
        """Each filing in scope, named as in citations ("AAPL 10-K FY2026"),
        in the order it was ingested."""
        from ingestion.filings import source_name

        clause, params = where(self.scope)
        rows = self.conn.execute(
            "SELECT ticker, form, fiscal_year, fiscal_period FROM chunks" + clause +
            " GROUP BY accession, ticker, form, fiscal_year, fiscal_period ORDER BY min(id)", params,
        ).fetchall()
        return [source_name({"ticker": t, "form": f, "fiscal_year": y, "fiscal_period": p})
                for t, f, y, p in rows]

    def filings(self) -> list[tuple[str, str, str, int, str]]:
        """(accession, ticker, form, fiscal_year, fiscal_period) of each filing
        in scope, for 4.3's filters. Read once per store."""
        if self._filings is None:
            clause, params = where(self.scope)
            self._filings = [tuple(r) for r in self.conn.execute(
                "SELECT DISTINCT accession, ticker, form, fiscal_year, fiscal_period FROM chunks" + clause,
                params).fetchall()]
        return self._filings

    @property
    def narrowed(self) -> bool:
        """Whether the scope picks companies, forms, years, periods or sections:
        a reader's choice (the UI's filter), which 4.3's filters leave alone.
        A scope of accessions alone (the evaluation's snapshot) is not one."""
        s = self.scope
        return bool(s.tickers or s.forms or s.fiscal_years or s.fiscal_periods or s.sections)

    @property
    def total_words(self) -> int:
        clause, params = where(self.scope)
        return int(self.conn.execute(f"SELECT coalesce(sum(words), 0) FROM chunks{clause}", params)
                   .fetchone()[0])

    # --- Searching -----------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        k: int,
        query: str | None = None,
        min_similarity: float | None = None,
        filters: Filters | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rank chunks by meaning, and by keyword overlap when a query is given.

        The same contract as `VectorStore.search`: the score returned is
        always the cosine similarity, while the keyword signal only changes
        the order; `min_similarity` drops chunks unlike the question unless
        their keyword score rescues them.
        """
        total = self.count(filters)
        if total == 0:
            return []

        k = min(k, total)
        hybrid = bool(query) and self.keyword is not None

        cosine, ids = self.candidates(query_vector, pool_size(k, total, hybrid), filters)
        if not len(ids):
            return []

        lexical = None
        if hybrid:
            fuse = FUSIONS[self.fusion or config.HYBRID_FUSION]
            cosine, ids, lexical, _ranking = fuse(cosine, ids, self.keyword.scores(query, ids))

        if min_similarity is not None:
            related = cosine >= min_similarity
            if lexical is not None:
                related |= lexical >= config.KEYWORD_RESCUE
            cosine, ids = cosine[related], ids[related]

        chosen = [int(i) for i in ids[:k]]
        chunks = self.chunks_by_id(chosen)
        return [(chunks[i], float(score)) for i, score in zip(chosen, cosine[:k])]

    def candidates(self, query_vector: np.ndarray, pool: int,
                   filters: Filters | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The `pool` chunks nearest in meaning, as (cosine, ids), best first."""
        probe = np.ascontiguousarray(query_vector, dtype="float32").reshape(-1)
        clause, params = where(self.scope, filters)
        rows = self.conn.execute(
            f"SELECT id, -(embedding <#> %s) FROM chunks{clause} ORDER BY embedding <#> %s, id LIMIT %s",
            [probe, *params, probe, pool],
        ).fetchall()
        return (np.array([r[1] for r in rows], dtype="float32"),
                np.array([r[0] for r in rows], dtype="int64"))

    def chunks_by_id(self, ids: Sequence[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        rows = self.conn.execute(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE id = ANY(%s)", [list(ids)])
        return {row[0]: to_chunk(row) for row in rows.fetchall()}


def pool_size(k: int, total: int, hybrid: bool) -> int:
    """How many candidates a search ranks, sized exactly as the FAISS store
    sizes them: every chunk below the limit, which makes the blend exact."""
    if hybrid and total <= config.HYBRID_EXACT_LIMIT:
        return total
    if hybrid:
        return min(total, max(k * config.HYBRID_POOL_MULTIPLIER, config.HYBRID_POOL_MIN))
    return k


class WrongEmbedModel(RuntimeError):
    """Stored vectors come from another model than the one questions are embedded with."""


def check_embed_model(conn: psycopg.Connection) -> None:
    """Refuse a database whose vectors are not all from config.EMBED_MODEL (4.6).

    Vectors from two models live in different spaces: a search across them
    runs, returns k chunks and ranks nonsense, with no error anywhere.
    """
    others = conn.execute("SELECT embed_model, count(*) FROM filings WHERE embed_model <> %s GROUP BY 1",
                          (config.EMBED_MODEL,)).fetchall()
    if others:
        found = ", ".join(f"{n} filings from {m}" for m, n in others)
        raise WrongEmbedModel(f"questions are embedded with {config.EMBED_MODEL}, but the database holds {found}:"
                              " run  python -m db.ingest --reembed  (from server/)")


def blend(cosine: np.ndarray, ids: np.ndarray, raw: np.ndarray):
    """The FAISS store's hybrid blend, unchanged: both signals on a 0-1 scale,
    weighted, and the pool re-ordered by the result.

    Returns (cosine, ids, lexical, ranking) in the new order. With no keyword
    match at all, the pool keeps its order by meaning and lexical and ranking
    are None.
    """
    if raw.max() <= 0:
        return cosine, ids, None, None
    lexical = raw / raw.max()
    spread = cosine.max() - cosine.min()
    dense = (cosine - cosine.min()) / spread if spread else cosine * 0
    ranking = (1 - config.KEYWORD_WEIGHT) * dense + config.KEYWORD_WEIGHT * lexical
    order = np.argsort(-ranking)
    return cosine[order], ids[order], lexical[order], ranking[order]


def rrf(cosine: np.ndarray, ids: np.ndarray, raw: np.ndarray):
    """Reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009) over the
    same pool `blend` re-orders (ROADMAP 4.5).

    The pool arrives best first by meaning, so a chunk's rank by meaning is
    its place in it (ties already broken by id). Its rank by keywords is its
    place among the chunks with a keyword match; a chunk with none gets no
    keyword term. Each chunk scores 1/(K + rank) summed over the two lists,
    K = `config.RRF_K`. Ties keep the order by meaning.

    Returns what `blend` returns, so the similarity floor and its keyword
    rescue (`lexical`, the keyword score over the pool's best) work unchanged.
    """
    if raw.max() <= 0:
        return cosine, ids, None, None
    n = len(ids)
    place = np.arange(n)
    by_keyword = np.lexsort((place, -raw))
    keyword_rank = np.empty(n, dtype=np.int64)
    keyword_rank[by_keyword] = place + 1
    k = config.RRF_K
    fused = 1.0 / (k + place + 1) + np.where(raw > 0, 1.0 / (k + keyword_rank), 0.0)
    order = np.lexsort((place, -fused))
    return cosine[order], ids[order], (raw / raw.max())[order], fused[order]


FUSIONS = {"blend": blend, "rrf": rrf}


def to_chunk(row) -> Chunk:
    """A row of CHUNK_COLUMNS as the Chunk the FAISS store would hold."""
    from ingestion.filings import source_name

    (_id, chunk_id, accession, ticker, form, year, period, page,
     start_char, end_char, start_word, end_word, text, section, kind) = row
    return Chunk(
        text=text,
        source=source_name({"ticker": ticker, "form": form, "fiscal_year": year, "fiscal_period": period}),
        page=page, chunk_id=chunk_id,
        start_word=start_word, end_word=end_word, start_char=start_char, end_char=end_char,
        ticker=ticker, accession=accession, form=form,
        fiscal_year=year if year is not None else 0,
        fiscal_period=period if period is not None else "",
        section=section or "",
        kind=kind,
    )
