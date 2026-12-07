"""What the API shares between requests (ROADMAP 2.5).

- Database connections, from a small pool that closes idle ones, so Neon's
  compute can still scale to zero when nobody is asking.
- Keyword search. By default it runs inside Neon (lakebase_text, NEO 2.6),
  so there is nothing to hold or rebuild here. With the fallback
  (`config.KEYWORD_ENGINE = "bm25"`) it is CompactBM25 in memory, from the
  disk cache when it still matches the chunks (db/keyword.py); every few
  minutes one cheap query checks whether the chunks changed (an ingest or the
  2.7 refresh), and the index is rebuilt if they did.
- The answer provider (Groq by default), metered per question by the pipeline.

The query embedder is loaded at start, not on the first question, so the
first visitor does not wait for it.
"""

from __future__ import annotations

import threading
import time
from contextlib import AbstractContextManager, contextmanager
from typing import Callable

import psycopg

from backend.providers.base import Provider
from db.keyword import KeywordIndex, LakebaseKeyword, fingerprint
from db.store import Filters, PgVectorStore, check_embed_model
from utils import config, logs

log = logs.get(__name__)

Connect = Callable[[], AbstractContextManager[psycopg.Connection]]


class Services:
    def __init__(self, connect: Connect, provider: Provider, keyword: KeywordIndex | None = None,
                 clock: Callable[[], float] = time.monotonic, close: Callable[[], None] | None = None):
        """`connect` lends a connection with pgvector registered, in autocommit."""
        self.connect, self.provider, self.clock = connect, provider, clock
        self._keyword = keyword
        self._checked = clock() if keyword is not None else float("-inf")
        self._fingerprint: dict | None = None   # of the chunks the index was built from
        self._lock = threading.Lock()
        self._close = close

    @classmethod
    def start(cls) -> Services:
        """The real thing: Neon's live index (DATABASE_URL), Groq, the embedder."""
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        from backend.llm import get_provider
        from db import connection
        from ingestion import embedder

        def configure(conn: psycopg.Connection) -> None:
            conn.autocommit = True
            register_vector(conn)

        pool = ConnectionPool(connection.url(connection.LIVE), min_size=0, max_size=4, max_idle=60,
                              kwargs={"connect_timeout": 15}, configure=configure, open=True)
        services = cls(pool.connection, get_provider(), close=pool.close)
        with services.connect() as conn:
            check_embed_model(conn)
        if config.KEYWORD_ENGINE == "bm25":
            with services.connect() as conn:
                services.keyword_index(conn)
        embedder.embed(["warm-up"])
        return services

    def close(self) -> None:
        if self._close:
            self._close()

    def keyword_index(self, conn: psycopg.Connection) -> KeywordIndex:
        """The keyword index over every stored chunk, rebuilt when they changed."""
        with self._lock:
            due = self.clock() - self._checked >= config.API_KEYWORD_RECHECK_SECONDS
            if self._keyword is None or due:
                if self._keyword is not None and self._fingerprint == fingerprint(conn):
                    self._checked = self.clock()
                    return self._keyword
                started = time.monotonic()
                self._keyword, from_cache = KeywordIndex.cached(conn)
                self._fingerprint = fingerprint(conn)
                self._checked = self.clock()
                log.info("keyword index: %d chunks %s in %.1fs", len(self._keyword),
                         "from the disk cache" if from_cache else "built from Postgres", time.monotonic() - started)
            return self._keyword

    def store(self, conn: psycopg.Connection, filters: Filters | None = None) -> PgVectorStore:
        """A store over the live index, narrowed to `filters` (a UI's company /
        year / quarter choice). Keyword statistics stay those of every chunk,
        as in the FAISS store."""
        keyword = LakebaseKeyword.live(conn) if config.KEYWORD_ENGINE == "lakebase" else self.keyword_index(conn)
        return PgVectorStore(conn, scope=filters, keyword=keyword)


@contextmanager
def lend(conn: psycopg.Connection):
    """A `Connect` over one existing connection (tests, scripts)."""
    yield conn
