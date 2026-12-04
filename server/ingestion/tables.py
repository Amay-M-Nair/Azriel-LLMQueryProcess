"""Tables of a 10-K or 10-Q as structured data and as table chunks (ROADMAP 4.2).

`extract(html, text, form)` reads every data table of a filing with
BeautifulSoup + lxml: its rows, each with a label, its cells as printed and
their values as numbers. Each table and each of its rows is also placed in
`text` - the filing's text as `document_loader.html_text` gives it, which the
golden spans, the chunks and the sections (4.1) all count offsets in - so a
table knows its section and a table chunk can be scored like any chunk.

What the filings print, and what is done with it:
- **A figure spread over cells.** EDGAR filings put "$" in a cell of its own,
  the figure in the next, and ")" or "%" in a third: "$ | (210,352 | )". The
  cells are merged into "$(210,352)", and its value is -210352.
- **Spacer cells** (empty, for column widths) are dropped.
- **Layout tables.** Headings and footnotes are often set in tables too
  (Walmart's "ITEM 1. | BUSINESS"). A data table has at least two rows of two
  or more cells, and at least one figure that is not a year.
- **Header rows** are the rows before the first one with a figure that is not a
  year: "(In millions) | 2026 | 2025 | 2024".
- **Microsoft's tables** come out of `html_text` one cell per line, because its
  HTML is pretty-printed and the 1.3 loader takes the line breaks inside a cell
  for new lines (NEO, 4.2). Here a row is a row, so its table chunks read as
  "Revenue | $331,839 | $281,724 | 18%".

A table chunk is the table's caption, its header rows, and as many of its rows
as fit in `config.CHUNK_WORDS`; a longer table is split into several chunks,
each with the caption and header repeated, and each spanning the text of its
own rows.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ingestion.document_loader import html_text

_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}
_NUMBER = re.compile(r"^\(?-?\$?\(?\d[\d,]*(\.\d+)?\)?%?\)?$")
_SUFFIXES = (")", "%", ")%", "%)")


@dataclass
class Row:
    label: str
    cells: list[str]                       # the figures as printed, "$" and ")" merged in
    values: list[float | None]             # each cell as a number, None if it is not one
    start_char: int = -1                   # where the row's text is in the filing's text
    end_char: int = -1


@dataclass
class Table:
    index: int                             # its place among the filing's data tables
    caption: str
    header: list[list[str]]
    rows: list[Row]
    start_char: int = -1                   # the table's text in the filing's text; -1 if not found
    end_char: int = -1
    section: str = ""

    def data(self) -> dict:
        """The JSONB stored in `tables.data`."""
        return {"caption": self.caption, "header": self.header, "rows": [asdict(r) for r in self.rows]}

    @property
    def located(self) -> bool:
        return self.start_char >= 0


def number(cell: str) -> float | None:
    """A printed figure as a number: "478,834" 478834.0, "$(210,352)" -210352.0,
    "4.7%" 4.7. Anything else (a label, a dash, "n/m") is None."""
    s = cell.replace(" ", "")
    if not _NUMBER.match(s):
        return None
    negative = "(" in s or s.startswith("-")
    digits = re.sub(r"[^\d.]", "", s)
    if not digits or digits == ".":
        return None
    value = float(digits)
    return -value if negative else value


def _year(value: float | None, cell: str) -> bool:
    return value is not None and value.is_integer() and 1990 <= value <= 2100 and re.fullmatch(r"\d{4}", cell)


def merge(cells: list[str]) -> list[str]:
    """Drop spacer cells; join "$" to the figure after it and ")" or "%" to the one before."""
    out: list[str] = []
    prefix = ""
    for cell in cells:
        if not cell:
            continue
        if cell in ("$", "($", "$(") :
            prefix += cell
            continue
        if cell in _SUFFIXES and out:
            out[-1] += cell
            continue
        out.append(prefix + cell)
        prefix = ""
    if prefix:
        out.append(prefix)
    return out


def _cell_text(cell) -> str:
    """A cell's visible text, blocks inside it (<p>, <div>, <br>) as spaces."""
    from bs4 import Comment, NavigableString

    parts = []
    for node in cell.descendants:
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            parts.append(str(node))
        elif node.name in _BLOCKS:
            parts.append(" ")
    return " ".join("".join(parts).split())


def _hidden(tag) -> bool:
    for t in [tag, *tag.parents]:
        name = getattr(t, "name", None)
        if name in ("ix:header", "head", "script", "style"):
            return True
        style = t.get("style") if hasattr(t, "get") else None
        if style and _HIDDEN_STYLE.search(style):
            return True
    return False


def _rows(table) -> tuple[list[list[str]], list]:
    """Each row's merged cells, and its <tr>."""
    out = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = [_cell_text(td) for td in tr.find_all(["td", "th"]) if td.find_parent("tr") is tr]
        out.append((merge(cells), tr))
    return out


def _structure(merged: list[list[str]], spans: list[tuple[int, int]] | None = None):
    """(header rows, data rows as Rows) - or None for a layout table. `spans`,
    one per row of `merged`, is where each row's text is in the filing's."""
    rows = []
    for cells, (start, end) in zip(merged, spans or [(-1, -1)] * len(merged)):
        if not cells:
            continue
        first_value = number(cells[0])
        label = cells[0] if first_value is None else ""
        figures = cells[1:] if label else cells
        rows.append(Row(label, figures, [number(c) for c in figures], start, end))
    if sum(len(r.cells) + bool(r.label) >= 2 for r in rows) < 2:
        return None

    def has_data(r: Row) -> bool:
        return any(v is not None and not _year(v, c) for v, c in zip(r.values, r.cells))

    first = next((i for i, r in enumerate(rows) if has_data(r)), None)
    if first is None:
        return None
    header = [([r.label] if r.label else []) + r.cells for r in rows[:first]]
    return header, rows[first:]


def _caption(text: str, start: int) -> str:
    """The table's title: up to two short lines of text just above it."""
    lines = []
    for line in reversed(text[max(0, start - 600):start].split("\n")[:-1] if start > 0 else []):
        line = line.strip()
        if not line or " | " in line or len(line) > 160 or re.fullmatch(r"\d{1,3}", line):
            if lines:
                break
            continue
        lines.append(line)
        if len(lines) == 2:
            break
    return " ".join(reversed(lines))


def extract(html: str, text: str, form: str = "") -> list[Table]:
    """Every data table in the filing, in order, each placed in `text`."""
    import warnings

    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    from ingestion import sections as sections_

    with warnings.catch_warnings():
        # Inline XBRL filings are XHTML; read as HTML, as a browser (and html_text) reads them.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    found = sections_.sections(text, form) if form else []
    tables: list[Table] = []
    cursor = 0
    for element in soup.find_all("table"):
        if element.find_parent("table") is not None or _hidden(element):
            continue
        rows = _rows(element)
        merged = [cells for cells, _ in rows]
        if _structure(merged) is None:
            continue
        own = html_text(str(element))
        position = text.find(own, cursor) if own else -1
        if position < 0 and own:
            position = text.find(own)
        spans = _row_spans(rows, text, position, position + len(own)) if position >= 0 else None
        header, data_rows = _structure(merged, spans)

        table = Table(len(tables), "", header, data_rows)
        if position >= 0:
            table.start_char, table.end_char = position, position + len(own)
            cursor = table.end_char
            table.caption = _caption(text, position)
            if found:
                table.section = sections_.section_at(found, position)
        tables.append(table)
    return tables


def _row_spans(rows, text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Each row's stretch of the filing's text, found in document order inside
    the table's own: a row is placed from its own <tr>, never matched by its
    cells, since a table can print the same row twice (three and six months)."""
    spans, cursor = [], start
    for _cells, tr in rows:
        own = html_text(str(tr))
        position = text.find(own, cursor, end) if own else -1
        if position < 0:
            spans.append((-1, -1))
            continue
        cursor = position + len(own)
        spans.append((position, cursor))
    return spans


# --- Table chunks ----------------------------------------------------------------------

def row_line(row: Row) -> str:
    return " | ".join(([row.label] if row.label else []) + row.cells)


def chunk_texts(table: Table, max_words: int) -> list[tuple[str, int, int]]:
    """The table as chunks: (text, start_char, end_char). Each holds the caption,
    the header rows and a run of whole rows, spanning those rows' text."""
    head = [table.caption] if table.caption else []
    head += [" | ".join(h) for h in table.header if h]
    head_words = sum(len(h.split()) for h in head)
    budget = max(max_words - head_words, max_words // 2)
    out, run, words = [], [], 0
    for row in table.rows:
        n = len(row_line(row).split())
        if run and words + n > budget:
            out.append(run)
            run, words = [], 0
        run.append(row)
        words += n
    if run:
        out.append(run)
    chunks = []
    for run in out:
        placed = [r for r in run if r.start_char >= 0]
        start = min(r.start_char for r in placed) if placed else table.start_char
        end = max(r.end_char for r in placed) if placed else table.end_char
        chunks.append(("\n".join(head + [row_line(r) for r in run]), start, end))
    return chunks
