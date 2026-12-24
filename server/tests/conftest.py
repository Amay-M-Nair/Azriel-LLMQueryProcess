"""Fixtures shared by the tests.

Tests that need a database use the Neon test branch (TEST_DATABASE_URL): each module gets brand-new schemas and drops
them afterwards. Without it they skip. DATABASE_URL, the live index, is never read here.
"""

import uuid
from contextlib import contextmanager

import numpy as np
import pytest

from tests.fakes import TinyStore


@pytest.fixture(autouse=True)
def _one_stage_at_a_time(request, monkeypatch):
    """Stages that add a model call or a database read are off unless a test's mark (pyproject.toml) turns them on, so a
    test queues replies only for the stages it is about. A machine with TRACING=1 must not trace the tests' questions."""
    from utils import config

    monkeypatch.setattr(config, "TRACING", False)
    for stage in ("hyde", "decompose", "verdict", "facts"):
        if f"{stage}_on" not in request.keywords:
            monkeypatch.setattr(config, stage.upper(), False)
    if "sorter_on" not in request.keywords:
        from backend import sorter

        monkeypatch.setattr(sorter, "sort", lambda question, pool, k, provider, parts=(), facts=None: (
            sorter.arrange(pool, None, k, facts), sorter.Sorting(len(pool), None, "not asked to sort")))


@pytest.fixture
def plain_search(monkeypatch):
    """No embedding model: the store decides what comes back."""
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.ones((len(batch), 3), dtype="float32"))


@pytest.fixture
def store():
    """Two chunks with their real vectors."""
    from ingestion import embedder
    from ingestion.chunker import Chunk

    chunks = [Chunk("Refunds are available within 30 days of purchase.", "refunds.pdf", 1, "refunds_page1_chunk0"),
              Chunk("Employees accrue 25 days of paid annual leave each year.", "leave.pdf", 1, "leave_page1_chunk0")]
    return TinyStore(chunks, embedder.embed([c.text for c in chunks]))


@pytest.fixture(scope="session")
def neon_admin():
    """One connection for creating and dropping schemas, shared: each new one costs a second or two."""
    from db import connection

    try:
        connection.url(connection.TEST)
    except connection.DatabaseNotConfigured as error:
        pytest.skip(str(error))
    with connection.connect(connection.TEST, register_vector=False) as conn:
        conn.autocommit = True
        yield conn


@pytest.fixture(scope="session")
def neon_schema(neon_admin):
    """A factory: `with neon_schema("t22") as conn:` gives a connection to a new, empty schema, dropped on exit."""
    from db import connection

    @contextmanager
    def make(prefix: str):
        name = f"{prefix}_{uuid.uuid4().hex[:10]}"
        neon_admin.execute(f'CREATE SCHEMA "{name}"')
        try:
            with connection.connect(connection.TEST, search_path=name, register_vector=False) as conn:
                yield conn
        finally:
            neon_admin.execute(f'DROP SCHEMA "{name}" CASCADE')

    return make


@pytest.fixture(scope="module")
def neon_migrated(neon_schema):
    """One fully migrated schema for a whole module, vector types registered, in autocommit."""
    from pgvector.psycopg import register_vector

    from db import migrate

    with neon_schema("tm") as conn:
        migrate.migrate(conn)
        register_vector(conn)
        yield conn
