"""Hybrid search over the chunks in Postgres: by meaning (pgvector) and by keywords (lakebase_text), blended.

A store's `scope` limits everything it reports (the evaluation scopes to the pinned snapshot); `filters` narrow one
search further.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from datetime import date
from typing import Sequence

import numpy as np
import psycopg

from ingestion.chunker import Chunk
from utils import config
from db.keyword import LakebaseKeyword

# What a Chunk is rebuilt from, in order.
CHUNK_COLUMNS = ("id, chunk_id, accession, ticker, form, fiscal_year, fiscal_period, page,"
                 " start_char, end_char, start_word, end_word, text, section, kind")


@dataclass(frozen=True)
class Filters:
    """Each field, when not empty, keeps only chunks whose value is one of those listed; the fields combine with AND."""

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
        """SQL conditions and their parameters. `= ANY(list)` never matches a NULL."""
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
                 keyword: LakebaseKeyword | None = None):
        """`conn` must have pgvector's types registered. Without `keyword`, search ranks by meaning alone."""
        self.conn = conn
        scope = scope or Filters()
        if not scope.kinds:
            scope = replace(scope, kinds=config.SEARCH_KINDS)
        self.scope = scope
        self.keyword = keyword
        self._counts: dict[Filters, int] = {}
        self._filings: list[tuple] | None = None
        self._period_ends: dict[str, date] | None = None

    # --- What the pipeline reads -------------------------------------------

    def count(self, filters: Filters | None = None) -> int:
        """Chunks in scope that pass `filters`, counted once each: a store is rebuilt after an ingest."""
        key = filters or Filters()
        if key not in self._counts:
            clause, params = where(self.scope, key)
            self._counts[key] = self.conn.execute(f"SELECT count(*) FROM chunks{clause}", params).fetchone()[0]
        return self._counts[key]

    def __len__(self) -> int:
        return self.count()

    @property
    def sources(self) -> list[str]:
        """Each filing in scope, named as in citations ("AAPL 10-K FY2026"), in the order it was ingested."""
        from ingestion.filings import source_name

        clause, params = where(self.scope)
        rows = self.conn.execute(
            "SELECT ticker, form, fiscal_year, fiscal_period FROM chunks" + clause +
            " GROUP BY accession, ticker, form, fiscal_year, fiscal_period ORDER BY min(id)", params,
        ).fetchall()
        return [source_name({"ticker": t, "form": f, "fiscal_year": y, "fiscal_period": p})
                for t, f, y, p in rows]

    def filings(self) -> list[tuple[str, str, str, int, str]]:
        """(accession, ticker, form, fiscal_year, fiscal_period) of each filing in scope. Read once per store."""
        if self._filings is None:
            clause, params = where(self.scope)
            self._filings = [tuple(r) for r in self.conn.execute(
                "SELECT DISTINCT accession, ticker, form, fiscal_year, fiscal_period FROM chunks" + clause,
                params).fetchall()]
        return self._filings

    def period_ends(self) -> dict[str, date]:
        """The date each filing's period ends, by accession. Read once per store."""
        if self._period_ends is None:
            self._period_ends = {a: end for a, end in self.conn.execute(
                "SELECT accession, period_end FROM filings WHERE period_end IS NOT NULL").fetchall()}
        return self._period_ends

    @property
    def narrowed(self) -> bool:
        """Whether the scope is a reader's choice (the UI's filter), which the question's own filter leaves alone. A
        scope of accessions alone (the evaluation's snapshot) is not one."""
        s = self.scope
        return bool(s.tickers or s.forms or s.fiscal_years or s.fiscal_periods or s.sections)

    # --- Searching -----------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        k: int,
        query: str | None = None,
        min_similarity: float | None = None,
        filters: Filters | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rank chunks by meaning, and by keyword overlap when a query is given."""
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
            cosine, ids, lexical = blend(cosine, ids, self.keyword.scores(query, ids))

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
    """How many candidates a search ranks: every chunk below the limit, which makes the blend exact."""
    if hybrid and total <= config.HYBRID_EXACT_LIMIT:
        return total
    if hybrid:
        return min(total, max(k * config.HYBRID_POOL_MULTIPLIER, config.HYBRID_POOL_MIN))
    return k


class WrongEmbedModel(RuntimeError):
    """Stored vectors come from another model than the one questions are embedded with."""


def check_embed_model(conn: psycopg.Connection) -> None:
    """Refuse a database whose vectors are not all from config.EMBED_MODEL: a search across two models runs, and ranks
    nonsense."""
    others = conn.execute("SELECT embed_model, count(*) FROM filings WHERE embed_model <> %s GROUP BY 1",
                          (config.EMBED_MODEL,)).fetchall()
    if others:
        found = ", ".join(f"{n} filings from {m}" for m, n in others)
        raise WrongEmbedModel(f"questions are embedded with {config.EMBED_MODEL}, but the database holds {found}")


def blend(cosine: np.ndarray, ids: np.ndarray, raw: np.ndarray):
    """Both signals on a 0-1 scale, weighted, and the pool re-ordered by the result: (cosine, ids, lexical).
    With no keyword match at all it keeps its order by meaning, and lexical is None."""
    if raw.max() <= 0:
        return cosine, ids, None
    lexical = raw / raw.max()
    spread = cosine.max() - cosine.min()
    dense = (cosine - cosine.min()) / spread if spread else cosine * 0
    ranking = (1 - config.KEYWORD_WEIGHT) * dense + config.KEYWORD_WEIGHT * lexical
    order = np.argsort(-ranking)
    return cosine[order], ids[order], lexical[order]


def to_chunk(row) -> Chunk:
    """A row of CHUNK_COLUMNS as a Chunk."""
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
