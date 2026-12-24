"""The visible text of an SEC filing's HTML (ROADMAP 1.3).

Every offset in the project (the golden spans, the chunks, the sections, the tables) counts in this text, so it is
changed only together with all of those. It knows block elements from inline ones, keeps a table row on one line with
cells joined by " | ", and drops what a reader never sees: scripts, styles and anything inside display:none, which in an
inline-XBRL filing is the hidden facts.
"""

import re
from html.parser import HTMLParser

_BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6",
          "table", "ul", "ol", "section", "article", "header", "footer", "hr", "blockquote", "pre"}
_CELL = {"td", "th"}
_VOID = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr", "source"}
_NEVER_SHOWN = {"script", "style", "head", "title", "noscript"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)


class _TextOfHtml(HTMLParser):
    """Collects visible text. Rows end lines; cells are joined with " | "."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool, bool]] = []   # (tag, hides its content, is a counted cell)
        self.hidden = 0
        self.in_cell = 0
        self.cell_open = False                           # a cell has been written on this row

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        hides = tag in _NEVER_SHOWN or tag == "ix:header" or bool(
            _HIDDEN_STYLE.search(dict(attrs).get("style") or "")
        )
        cell = tag in _CELL and not self.hidden and not hides
        if tag not in _VOID:
            self.stack.append((tag, hides, cell))
            self.hidden += hides
        if self.hidden:
            return
        if tag in ("tr", "table"):
            self.parts.append("\n")
            self.cell_open = False
        elif cell:
            if self.cell_open:
                self.parts.append(" | ")
            self.cell_open = True
            self.in_cell += 1
        elif tag in _BLOCK:
            # EDGAR wraps cell contents in <div>/<p>; inside a cell that is not a new line.
            self.parts.append(" " if self.in_cell else "\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag.lower() not in _VOID:      # <div/> opens and closes at once
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in _VOID or not any(t == tag for t, _, _ in self.stack):
            return                        # a stray close tag: ignore it rather than unwind everything
        while self.stack:
            open_tag, hides, cell = self.stack.pop()
            self.hidden -= hides
            self.in_cell -= cell
            if open_tag == tag:
                break
        if self.hidden:
            return
        if tag in ("tr", "table"):
            self.parts.append("\n")
            self.cell_open = False
        elif tag in _BLOCK:
            self.parts.append(" " if self.in_cell else "\n")

    def handle_data(self, data):
        if not self.hidden:
            # Inside a table row a line break in the source must not end the line: Microsoft's tables are pretty-printed.
            in_row = self.in_cell or any(tag == "tr" for tag, _, _ in self.stack)
            self.parts.append(data.replace("\r", " ").replace("\n", " ") if in_row else data)


def html_text(document: str) -> str:
    """The visible text of an HTML document: one block, or one table row, per line."""
    parser = _TextOfHtml()
    parser.feed(document)
    parser.close()
    lines = []
    for line in "".join(parser.parts).split("\n"):
        # Every run of whitespace is one space, and the empty cells filings use for spacing are dropped.
        cells = [" ".join(cell.split()) for cell in line.split(" | ")]
        line = " | ".join(cell for cell in cells if cell)
        if line:
            lines.append(line)
    return "\n".join(lines)
