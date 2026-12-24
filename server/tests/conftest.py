"""Fixtures for tests that need the Neon test branch (TEST_DATABASE_URL).

Each test module gets brand-new schemas on the `test` branch and drops them
afterwards, so tests start from nothing and never see each other's rows.
Without TEST_DATABASE_URL these tests skip, and a skipped roadmap check
counts as not done. DATABASE_URL, the live index, is never read here.
"""

import uuid
from contextlib import contextmanager

import pytest


@pytest.fixture(autouse=True)
def _without_hyde(request, monkeypatch):
    """HyDE is on in the build (5.3) and costs one more model call a filing
    question. Tests of the other stages queue their fake replies without it, so
    it is off unless a test is marked `hyde_on` (those test HyDE itself)."""
    if "hyde_on" not in request.keywords:
        from utils import config

        monkeypatch.setattr(config, "HYDE", False)


@pytest.fixture(autouse=True)
def _without_split(request, monkeypatch):
    """The split route (6.1) is on in the build and adds the planner's and the
    figure reader's calls to a fourth-quarter, comparison or summary question.
    Tests of the other stages queue their fake replies without them, so it is
    off unless a test is marked `decompose_on` (those test the route itself)."""
    if "decompose_on" not in request.keywords:
        from utils import config

        monkeypatch.setattr(config, "DECOMPOSE", False)


@pytest.fixture(autouse=True)
def _without_sorter(request, monkeypatch):
    """The sorter (NEO, "A wide pool and a sorter") adds a call to every filing question. Tests of the other stages
    queue their fake replies without it, so it is off unless a test is marked `sorter_on`."""
    if "sorter_on" not in request.keywords:
        from utils import config

        monkeypatch.setattr(config, "SORT_POOL", 0)


@pytest.fixture(autouse=True)
def _without_verdict(request, monkeypatch):
    """The verdict (7.4) adds a checker call and a table read after the answer. Tests of the other stages queue
    their fake replies without them, so it is off unless a test is marked `verdict_on`."""
    if "verdict_on" not in request.keywords:
        from utils import config

        monkeypatch.setattr(config, "VERDICT", False)


@pytest.fixture(autouse=True)
def _without_facts(request, monkeypatch):
    """XBRL facts (NEO P6) are looked up in Neon and added to the excerpts. Tests of the other stages have no
    facts table behind their stores, so they are off unless a test is marked `facts_on`."""
    if "facts_on" not in request.keywords:
        from utils import config

        monkeypatch.setattr(config, "FACTS", False)


@pytest.fixture(autouse=True)
def _without_tracing(monkeypatch):
    """A machine with TRACING=1 in its .env must not fill its MLflow store with the tests' questions (8.3)."""
    from utils import config

    monkeypatch.setattr(config, "TRACING", False)


@pytest.fixture(scope="session")
def neon_admin():
    """One connection for creating and dropping schemas, shared: each new
    connection to Neon costs a second or two."""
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
    """A factory: `with neon_schema("t22") as conn:` gives a connection whose
    search path starts in a new, empty schema, dropped on exit."""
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
    """One fully migrated schema for a whole module, vector types registered,
    in autocommit."""
    from pgvector.psycopg import register_vector

    from db import migrate

    with neon_schema("tm") as conn:
        migrate.migrate(conn)
        register_vector(conn)
        yield conn
