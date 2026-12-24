"""Keyword (BM25) scores from Neon's lakebase_text index, inside Postgres (NEO D4)."""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np
import psycopg

from utils import config, logs

log = logs.get(__name__)


class LakebaseKeyword:
    """BM25 over one table's `tsv` column. Its statistics come from the whole table, whatever a search filters."""

    SCHEMA = "eval_kw"
    LIVE_INDEX = "chunks_tsv_bm25"   # migration 003, over every chunk in the live index

    def __init__(self, conn: psycopg.Connection, table: str, index: str):
        self.conn, self.table, self.index = conn, table, index

    @classmethod
    def live(cls, conn: psycopg.Connection) -> LakebaseKeyword:
        """Over every chunk in `chunks`: what the service searches."""
        return cls(conn, "chunks", cls.LIVE_INDEX)

    @classmethod
    def reindex(cls, conn: psycopg.Connection) -> None:
        """Rebuild the live index's statistics, which drift as filings are added."""
        if conn.execute("SELECT to_regclass(%s)", [cls.LIVE_INDEX]).fetchone()[0] is not None:
            conn.execute(f"REINDEX INDEX {cls.LIVE_INDEX}")
            log.info("lakebase: reindexed %s", cls.LIVE_INDEX)

    @classmethod
    def for_snapshot(cls, conn: psycopg.Connection, snapshot: dict, schema: str = SCHEMA) -> LakebaseKeyword:
        """Over the pinned snapshot's chunks alone, in a table of their own, so a refresh never moves a score."""
        from psycopg import sql

        kinds = list(config.SEARCH_KINDS)
        table = f"snapshot_v{snapshot['version']}"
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
