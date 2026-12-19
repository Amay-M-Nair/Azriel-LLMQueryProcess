"""The XBRL facts of a 10-K or 10-Q (NEO P6, built in 7.3).

Every filing in the snapshot is inline XBRL: each figure in a statement or a
note is tagged where it is printed (`<ix:nonFraction name="us-gaap:Revenues"
contextRef="c-4" unitRef="usd" scale="6">478,834</ix:nonFraction>`), and the
filing's header says what each `contextRef` means (a period, and the segment it
is for) and each `unitRef`. `ingestion.document_loader` drops that hidden header
and reads only the text; this reads the facts.

What a fact gives that a text chunk does not:
- **The exact period**: start and end dates, so three months, nine months and a
  full year are never guessed from a column header.
- **The exact value and unit**: dollars, shares, per-share dollars; scaled by
  the tag's `scale`, with its sign.
- **The measure**: the concept (`us-gaap:Revenues`) and the segment it is for
  (`ProductOrServiceAxis=IPhoneMember`).

A fact is not named in words by the filing's own HTML, only by its concept. So
each also gets the label of the table row it is printed in ("Total net sales"),
and a fact printed outside a table has the concept's name read as words.

Facts that cannot be read (a format this does not know, a value that is not a
number) are skipped, and counted.
"""

from __future__ import annotations

import html as htmllib
import re
from dataclasses import dataclass
from datetime import date

_CONTEXT = re.compile(r"<xbrli:context\s+id=\"([^\"]+)\"[^>]*>(.*?)</xbrli:context>", re.DOTALL | re.IGNORECASE)
_UNIT = re.compile(r"<xbrli:unit\s+id=\"([^\"]+)\"[^>]*>(.*?)</xbrli:unit>", re.DOTALL | re.IGNORECASE)
_FACT = re.compile(r"<ix:nonfraction\b([^>]*)>(.*?)</ix:nonfraction>", re.DOTALL | re.IGNORECASE)
_ATTRIBUTE = re.compile(r"([\w:.-]+)\s*=\s*\"([^\"]*)\"")
_TAG = re.compile(r"<[^>]+>")
_MEMBER = re.compile(r"<xbrldi:explicitmember\s+dimension=\"([^\"]+)\"[^>]*>([^<]+)</xbrldi:explicitmember>", re.IGNORECASE)
_DATE = re.compile(r"<xbrli:(startdate|enddate|instant)>\s*([\d-]+)\s*</xbrli:\1>", re.IGNORECASE)
_MEASURE = re.compile(r"<xbrli:measure>\s*([^<\s]+)\s*</xbrli:measure>", re.IGNORECASE)
_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_WORDS = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ZERO_WORDS = {"no", "none", "nil", "zero", "-", "—", "–"}


@dataclass
class Fact:
    concept: str                  # "us-gaap:Revenues"
    label: str                    # the table row it is printed in, else the concept read as words
    start: date | None            # a duration's first day; None for a point in time
    end: date                     # its last day, or the day a point in time is at
    unit: str                     # "USD", "shares", "USD/share", "pure"
    value: float                  # in the unit itself: 478,834 million is 478834000000
    decimals: int | None
    dimensions: str               # "ProductOrServiceAxis=IPhoneMember;..." or ""
    in_table: bool = False

    @property
    def days(self) -> int | None:
        return None if self.start is None else (self.end - self.start).days + 1

    @property
    def duration(self) -> str | None:
        """3M, 6M, 9M or FY for a period of about that length; None for a point in time or another length."""
        days = self.days
        for key, low, high in (("3M", 80, 100), ("6M", 170, 195), ("9M", 260, 285), ("FY", 350, 375)):
            if days is not None and low <= days <= high:
                return key
        return None


def concept_words(concept: str) -> str:
    """"us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax" as "Revenue From Contract With Customer ..."."""
    return _WORDS.sub(" ", concept.split(":")[-1])


def _attributes(raw: str) -> dict[str, str]:
    return {k.lower(): v for k, v in _ATTRIBUTE.findall(raw)}


def _text(markup: str) -> str:
    return " ".join(htmllib.unescape(_TAG.sub(" ", markup)).split())


def contexts(document: str) -> dict[str, tuple[date | None, date, str]]:
    """Each context's (start, end, dimensions); a point in time has no start."""
    out = {}
    for ident, body in _CONTEXT.findall(document):
        found = {kind.lower(): value for kind, value in _DATE.findall(body)}
        try:
            end = date.fromisoformat(found.get("enddate") or found["instant"])
            start = date.fromisoformat(found["startdate"]) if "startdate" in found else None
        except (KeyError, ValueError):
            continue
        dims = ";".join(sorted(f"{d.split(':')[-1]}={m.split(':')[-1]}" for d, m in _MEMBER.findall(body)))
        out[ident] = (start, end, dims)
    return out


def units(document: str) -> dict[str, str]:
    """Each unit id's name: "USD", "shares", "USD/share" or "pure"."""
    out = {}
    for ident, body in _UNIT.findall(document):
        measures = [m.split(":")[-1] for m in _MEASURE.findall(body)]
        if measures:
            out[ident] = "/".join(measures[:2]) if len(measures) > 1 else measures[0]
    return out


def number(text: str, attributes: dict[str, str]) -> float | None:
    """The tagged figure as a number in its own unit, or None when it cannot be read."""
    fmt = attributes.get("format", "").lower()
    cleaned = text.strip()
    if "zerodash" in fmt or "fixed-zero" in fmt or cleaned.lower() in _ZERO_WORDS:
        value = 0.0
    else:
        if "words" in fmt:
            return None
        if "commadecimal" in fmt:
            cleaned = cleaned.replace(".", "").replace(" ", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "").replace(" ", "")
        cleaned = cleaned.strip("$()%")
        try:
            value = float(cleaned)
        except ValueError:
            return None
    value *= 10 ** int(attributes.get("scale") or 0)
    return -value if attributes.get("sign") == "-" else value


def row_label(document: str, at: int) -> str:
    """The label of the table row the fact at `at` is printed in: the first cell of its row that has words."""
    start = document.rfind("<tr", max(0, at - 6000), at)
    if start == -1 or document.rfind("</tr", start, at) != -1:
        return ""
    for cell in _CELL.findall(document[start:at]):
        label = _text(cell)
        if "<ix:" in cell.lower():
            break
        if re.search(r"[A-Za-z]{3}", label):
            return label[:140]
    return ""


def extract(document: str) -> tuple[list[Fact], dict[str, int]]:
    """Every readable fact of an inline-XBRL filing, once each, and how many could not be read."""
    said, unit_names = contexts(document), units(document)
    facts, seen, skipped = [], set(), {"unreadable": 0, "no context": 0, "no unit": 0}
    for match in _FACT.finditer(document):
        attributes = _attributes(match.group(1))
        context = said.get(attributes.get("contextref", ""))
        unit = unit_names.get(attributes.get("unitref", ""))
        if context is None:
            skipped["no context"] += 1
            continue
        if unit is None:
            skipped["no unit"] += 1
            continue
        value = number(_text(match.group(2)), attributes)
        if value is None:
            skipped["unreadable"] += 1
            continue
        concept = attributes.get("name", "")
        start, end, dims = context
        key = (concept, start, end, dims, unit, value)
        if key in seen:
            continue
        seen.add(key)
        label = row_label(document, match.start())
        decimals = attributes.get("decimals")
        facts.append(Fact(concept, label or concept_words(concept), start, end, unit, value,
                          int(decimals) if decimals and decimals.lstrip("-").isdigit() else None, dims,
                          in_table=bool(label)))
    return facts, skipped
