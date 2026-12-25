"""What the API shares between requests: a small connection pool and the answer provider."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Callable

import psycopg

from backend.providers.base import Provider
from db.keyword import LakebaseKeyword
from db.store import Filters, PgVectorStore, check_embed_model

Connect = Callable[[], AbstractContextManager[psycopg.Connection]]


class Services:
    def __init__(self, connect: Connect, provider: Provider, close: Callable[[], None] | None = None):
        """`connect` lends a connection with pgvector registered, in autocommit."""
        self.connect, self.provider = connect, provider
        self._close = close
        self._checked = False

    @classmethod
    def start(cls) -> Services:
        """The real thing: Neon's live index, Groq, the embedder. Neon is left asleep until somebody asks, and the pool
        closes idle connections, so it can go back to sleep."""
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
        embedder.embed(["warm-up"])
        return cls(pool.connection, get_provider(), close=pool.close)

    def close(self) -> None:
        if self._close:
            self._close()

    def store(self, conn: psycopg.Connection, filters: Filters | None = None) -> PgVectorStore:
        """A store over the live index, narrowed to `filters` (the reader's company / year / quarter choice)."""
        if not self._checked:                                    # once, with the first question
            check_embed_model(conn)
            self._checked = True
        return PgVectorStore(conn, scope=filters, keyword=LakebaseKeyword.live(conn))
