"""Read the structured tables of a filing back from Neon (ROADMAP 4.2 stored them; 7.3 reads them).

`tables.data` holds each table's header rows and each row's label, cells as
printed and values as numbers (`ingestion.tables.Table.data`), and `tables`
carries the stretch of the filing's text it occupies, in the same offsets as
`chunks`. A chunk's `start_char` and `end_char` therefore find the tables, and
rows, behind it.
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg


@dataclass
class StoredRow:
    label: str
    cells: list[str]
    values: list[float | None]
    start_char: int
    end_char: int


@dataclass
class StoredTable:
    index: int
    caption: str
    section: str
    header: list[list[str]]
    rows: list[StoredRow]


def overlapping(conn: psycopg.Connection, accession: str, start_char: int, end_char: int) -> list[StoredTable]:
    """The tables of `accession` that share text with [start_char, end_char), in the filing's order."""
    found = conn.execute(
        "SELECT idx, caption, section, data FROM tables"
        " WHERE accession = %s AND start_char >= 0 AND start_char < %s AND end_char > %s ORDER BY idx",
        (accession, end_char, start_char)).fetchall()
    return [StoredTable(index, caption or data.get("caption") or "", section or "", data.get("header") or [],
                        [StoredRow(r["label"], r["cells"], r["values"], r.get("start_char", -1), r.get("end_char", -1))
                         for r in data.get("rows", [])])
            for index, caption, section, data in found]
