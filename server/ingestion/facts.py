"""The XBRL facts of a 10-K or 10-Q (NEO P6, built with 7.3).

Every filing in the snapshot is inline XBRL. Each figure is tagged where it is
printed:

    <ix:nonFraction name="us-gaap:Revenues" contextRef="c-4" unitRef="usd" scale="6"
                    decimals="-6">478,834</ix:nonFraction>

and the filing's hidden header says what each context is (a period, and the
segment the figure is for) and what each unit is. `ingestion.document_loader`
drops that header and reads the text; this reads the facts.

What a fact gives that a passage does not: the exact period (start and end
dates), the exact value in its unit (scaled by `scale`, signed by `sign`), and the
segment it is about (`ProductOrServiceAxis=IPhoneMember`; a typed dimension, such as
a date the figure is expected by, is kept the same way: `...StartDateAxis=2026-09-27`).
So a figure for a segment, or for part of a total, is never mistaken for the
company's whole figure.

The HTML names a fact by its concept only. So each fact is also labelled with the
row it is printed in ("Total net sales"): a fact printed both in a statement and in
the prose keeps the table's copy. A fact printed only in prose is labelled with its
concept read as words.

What cannot be read is skipped and counted: a context or unit the header does not
define, a value that is not a number (one written in words other than "no" or
"none"), and a nil fact.
"""

from __future__ import annotations

import html as htmllib
import re
from dataclasses import dataclass
from datetime import date

_CONTEXT = re.compile(r"<xbrli:context\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</xbrli:context>", re.DOTALL | re.IGNORECASE)
_UNIT = re.compile(r"<xbrli:unit\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</xbrli:unit>", re.DOTALL | re.IGNORECASE)
_FACT = re.compile(r"<ix:nonfraction\b([^>]*?)(/>|>(.*?)</ix:nonfraction>)", re.DOTALL | re.IGNORECASE)
_ATTRIBUTE = re.compile(r"([\w:.-]+)\s*=\s*\"([^\"]*)\"")
_DATE = re.compile(r"<xbrli:(startdate|enddate|instant)>\s*([\d-]+)\s*</xbrli:\1>", re.IGNORECASE)
_EXPLICIT = re.compile(r"<xbrldi:explicitmember\b[^>]*\bdimension=\"([^\"]+)\"[^>]*>([^<]+)</xbrldi:explicitmember>",
                       re.IGNORECASE)
_TYPED = re.compile(r"<xbrldi:typedmember\b[^>]*\bdimension=\"([^\"]+)\"[^>]*>(.*?)</xbrldi:typedmember>",
                    re.DOTALL | re.IGNORECASE)
_MEASURE = re.compile(r"<xbrli:measure>\s*([^<\s]+)\s*</xbrli:measure>", re.IGNORECASE)
_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ZERO = {"", "-", "\u2014", "\u2013", "no", "none", "nil", "zero"}
ROW_REACH = 6000          # how far back a fact's <tr> may start: a row is never longer than this


@dataclass
class Fact:
    concept: str               # "us-gaap:Revenues"
    label: str                 # the table row it is printed in, else the concept read as words
    start: date | None         # a duration's first day; None for a point in time
    end: date                  # its last day, or the day the point in time is at
    unit: str                  # "USD", "shares", "USD/shares", "pure"
    value: float               # in the unit itself (478,834 million is 478834000000), signed
    decimals: int | None
    dimensions: str            # "ProductOrServiceAxis=IPhoneMember;..." sorted, or "" for the whole company
    in_table: bool = False

    @property
    def days(self) -> int | None:
        return None if self.start is None else (self.end - self.start).days + 1

    @property
    def duration(self) -> str | None:
        """3M, 6M, 9M or FY for a period about that long (13, 26, 39 or 52/53 weeks); None otherwise."""
        if self.days is None:
            return None
        for key, low, high in (("3M", 80, 100), ("6M", 170, 195), ("9M", 260, 285), ("FY", 350, 375)):
            if low <= self.days <= high:
                return key
        return None


def concept_words(concept: str) -> str:
    """"us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax" as "Revenue From Contract With Customer ..."."""
    return _CAMEL.sub(" ", concept.split(":")[-1])


def text_of(markup: str) -> str:
    return " ".join(htmllib.unescape(_TAG.sub(" ", markup)).split())


def contexts(document: str) -> dict[str, tuple[date | None, date, str]]:
    """Each context's (start, end, dimensions). A point in time has no start; a context with no date is left out."""
    out = {}
    for ident, body in _CONTEXT.findall(document):
        dates = {kind.lower(): value for kind, value in _DATE.findall(body)}
        try:
            end = date.fromisoformat(dates.get("enddate") or dates["instant"])
            start = date.fromisoformat(dates["startdate"]) if "startdate" in dates else None
        except (KeyError, ValueError):
            continue
        members = [(d, m.strip()) for d, m in _EXPLICIT.findall(body)]
        members += [(d, text_of(v)) for d, v in _TYPED.findall(body)]
        dims = ";".join(sorted(f"{d.split(':')[-1]}={m.split(':')[-1]}" for d, m in members))
        out[ident] = (start, end, dims)
    return out


def units(document: str) -> dict[str, str]:
    """Each unit's name: "USD", "shares", "pure", or a ratio such as "USD/shares"."""
    out = {}
    for ident, body in _UNIT.findall(document):
        measures = [m.split(":")[-1] for m in _MEASURE.findall(body)]
        if measures:
            out[ident] = "/".join(measures[:2])
    return out


def number(shown: str, attributes: dict[str, str]) -> float | None:
    """The tagged figure in its own unit, or None when it cannot be read: "1,174" with scale 6 and sign "-" is
    -1174000000; a dash is zero."""
    fmt = attributes.get("format", "").lower()
    cleaned = shown.strip()
    if "zerodash" in fmt or "fixed-zero" in fmt or cleaned.lower() in _ZERO:
        value = 0.0
    elif "words" in fmt:
        return None
    else:
        if "commadecimal" in fmt:
            cleaned = cleaned.replace(".", "").replace(" ", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "").replace(" ", "")
        cleaned = cleaned.strip("$()%\u00a0")
        try:
            value = float(cleaned)
        except ValueError:
            return None
    try:
        value *= 10 ** int(attributes.get("scale") or 0)
    except ValueError:
        return None
    return -value if attributes.get("sign") == "-" else value


def row_label(document: str, at: int) -> str:
    """The label of the table row the fact at `at` is printed in: the first cell before it with words. A fact
    in its row's first cell, or not in a table row at all, has none."""
    start = document.rfind("<tr", max(0, at - ROW_REACH), at)
    if start == -1 or document.rfind("</tr", start, at) != -1:
        return ""
    for cell in _CELL.findall(document[start:at]):
        if "<ix:nonfraction" in cell.lower():
            return ""
        label = text_of(cell)
        if re.search(r"[A-Za-z]{3}", label):
            return label[:140]
    return ""


def extract(document: str) -> tuple[list[Fact], dict[str, int]]:
    """Every readable fact of an inline-XBRL filing, once each, and how many were skipped and why."""
    said, unit_names = contexts(document), units(document)
    kept: dict[tuple, Fact] = {}
    skipped = {"nil": 0, "unreadable": 0, "no context": 0, "no unit": 0}
    for match in _FACT.finditer(document):
        attributes = {k.lower(): v for k, v in _ATTRIBUTE.findall(match.group(1))}
        if attributes.get("xsi:nil", "").lower() == "true" or match.group(2) == "/>":
            skipped["nil"] += 1
            continue
        context = said.get(attributes.get("contextref", ""))
        unit = unit_names.get(attributes.get("unitref", ""))
        if context is None:
            skipped["no context"] += 1
            continue
        if unit is None:
            skipped["no unit"] += 1
            continue
        value = number(text_of(match.group(3) or ""), attributes)
        if value is None:
            skipped["unreadable"] += 1
            continue
        concept = attributes.get("name", "")
        start, end, dims = context
        key = (concept, start, end, dims, unit, value)
        if key in kept and kept[key].in_table:
            continue                                      # the table's copy is already kept
        label = row_label(document, match.start())
        if key in kept and not label:
            continue                                      # both outside tables: the first stays
        decimals = attributes.get("decimals", "")
        kept[key] = Fact(concept, label or concept_words(concept), start, end, unit, value,
                         int(decimals) if decimals.lstrip("-").isdigit() else None, dims, in_table=bool(label))
    return list(kept.values()), skipped
