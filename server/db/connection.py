"""Connections to Neon: `DATABASE_URL`, the live index, and `TEST_DATABASE_URL`, the only one tests may touch. Both
direct (unpooled), as migrations need."""

import os

import psycopg

from utils.logs import redact

LIVE = "DATABASE_URL"
TEST = "TEST_DATABASE_URL"

# Neon closes an idle connection without telling the client, and a query on it then waits for hours. With these it raises
# within about a minute.
KEEPALIVES = {"keepalives": 1, "keepalives_idle": 20, "keepalives_interval": 5,
              "keepalives_count": 3, "tcp_user_timeout": 45_000}


class DatabaseNotConfigured(RuntimeError):
    pass


def url(variable: str = LIVE) -> str:
    value = (os.environ.get(variable) or "").strip()
    if not value:
        raise DatabaseNotConfigured(f"{variable} is not set. Put the Neon connection string in .env.")
    if variable == TEST and value == (os.environ.get(LIVE) or "").strip():
        # A test that wipes its schema must never be able to reach the live data.
        raise DatabaseNotConfigured(f"{TEST} is the same as {LIVE}. Point it at the Neon test branch.")
    return value


def connect(variable: str = LIVE, *, search_path: str | None = None,
            register_vector: bool = True) -> psycopg.Connection:
    """A connection with pgvector's types registered, so a numpy array goes in as a `vector` and comes back as one."""
    options = f"-c search_path={search_path},public" if search_path else None
    try:
        conn = psycopg.connect(url(variable), options=options, connect_timeout=15, **KEEPALIVES)
    except psycopg.OperationalError as error:
        # libpq echoes the connection string in some errors; never print the password.
        raise psycopg.OperationalError(redact(str(error))) from None
    if register_vector:
        from pgvector.psycopg import register_vector as register

        register(conn)
    return conn
