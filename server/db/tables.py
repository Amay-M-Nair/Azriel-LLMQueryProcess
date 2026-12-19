"""The structured tables of a filing, read back from Neon (stored by 4.2, read by 7.3).

`tables.data` holds each table's caption, header rows, and each row's label,
cells as printed and values as numbers (`ingestion.tables.Table.data`), and the
`tables` row carries the stretch of the filing's text it occupies, in the same
offsets as `chunks`. So a chunk's accession and offsets find the tables, and the
rows, its text was cut from.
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


def _table(index: int, caption: str | None, section: str | None, data: dict) -> StoredTable:
    rows = [StoredRow(r.get("label", ""), r.get("cells", []), r.get("values", []),
                      r.get("start_char", -1), r.get("end_char", -1)) for r in data.get("rows", [])]
    return StoredTable(index, caption or data.get("caption") or "", section or "", data.get("header") or [], rows)


def overlapping(conn: psycopg.Connection, accession: str, start_char: int, end_char: int) -> list[StoredTable]:
    """The tables of `accession` that share text with [start_char, end_char), in the filing's order."""
    return overlapping_many(conn, [(accession, start_char, end_char)])[0]


def overlapping_many(conn: psycopg.Connection, spans: list[tuple[str, int, int]]) -> list[list[StoredTable]]:
    """`overlapping` for several (accession, start, end) spans in one round trip: one list per span, in order.

    A span that is not located in its filing (an offset below 0, as an XBRL fact's) has no tables.
    """
    located = [(k, a, s, e) for k, (a, s, e) in enumerate(spans) if s >= 0 and e > s]
    out: list[list[StoredTable]] = [[] for _ in spans]
    if not located:
        return out
    values = ", ".join("(%s::int, %s::text, %s::int, %s::int)" for _ in located)
    params = [x for row in located for x in row]
    found = conn.execute(
        f"SELECT v.k, t.idx, t.caption, t.section, t.data FROM (VALUES {values}) AS v(k, acc, s, e)"
        " JOIN tables t ON t.accession = v.acc AND t.start_char >= 0 AND t.start_char < v.e AND t.end_char > v.s"
        " ORDER BY v.k, t.idx", params).fetchall()
    for k, index, caption, section, data in found:
        out[k].append(_table(index, caption, section, data))
    return out
