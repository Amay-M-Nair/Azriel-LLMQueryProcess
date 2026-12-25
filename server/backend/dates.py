"""The dates a question names, however it words them: "September 30, 2026", "the March quarter", "July to September 2025".
Which filing each is, `backend.filters` settles: the filings know each company's calendar."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_DAY, _YEAR = r"(\d{1,2})(?:st|nd|rd|th)?", r"((?:19|20)\d\d)"
YEAR = re.compile(rf"\b{_YEAR}\b")
#: "... and 2025": the same date of another year.
_MORE_YEARS = rf"((?:(?:\s*,\s*|,?\s+(?:and|or|to|with|versus|vs\.?)\s+){_YEAR}\b)*)"
_DATE = re.compile(rf"\b{_MONTH}\s+{_DAY},?\s+{_YEAR}{_MORE_YEARS}\b", re.IGNORECASE)
#: Said as `_DATE` says them: 9/30/2026, 2026-09-30, "30 September 2026".
_OTHERWISE = re.compile(rf"\b(?:(\d{{1,2}})/(\d{{1,2}})/((?:20)?\d\d)|(20\d\d)-(\d\d)-(\d\d)|{_DAY}\s+{_MONTH},?\s+{_YEAR})\b", re.IGNORECASE)
_PART, _TO = r"(?:(?:early|mid|late)[\s-]+)?", r"(?:-|\u2013|\u2014|(?:to|through|thru|until|till)\b)"
#: "September 2026", "the March quarter of 2026", and with the month a range starts in: "from late June to September 2026",
#: "between July and September 2026". Not a month that starts a range whose end gives no year.
_IN_MONTHS = re.compile(
    rf"(?:(between\s+)?{_PART}\b{_MONTH}(?:,?\s+{_YEAR})?\s*(?(1)(?:and\b|{_TO})|{_TO})\s*{_PART})?"
    rf"\b{_MONTH}(\s+quarter)?(?:,?\s+|\s+(?:of|in)\s+){_YEAR}(\s+quarter)?{_MORE_YEARS}\b(?!\s*{_TO}\s*{_PART}{_MONTH}\b)", re.IGNORECASE)

# What stands before a date says what it is. Something happens "on" a day; a period ends, and a balance stands, "at" one.
_ON = re.compile(r"(?<!ended )(?<!ending )\bon\s+$", re.IGNORECASE)
_THROUGH = re.compile(r"\bthrough\s+(?:the\s+end\s+of\s+)?$", re.IGNORECASE)
_A_QUARTER = re.compile(r"(?:quarter|three[- ]months?(?: period)?),?\s+(?:that\s+)?end(?:ed|ing)\s+(?:on\s+|in\s+)?$", re.IGNORECASE)
_CLOSES = re.compile(r"(?:\b(?:as of|as at|at|ended|ending|end of|through)|\b(?:year|quarter|months) to)\s+(?:the\s+)?(?:end of\s+|in\s+)?$", re.IGNORECASE)
#: No period to look up: "since March 2026", "notes due May 2030".
_NOT_A_PERIOD = re.compile(r"\b(?:since|after|before|until|till|by|due|(?:matur|expir)\w+)\s+(?:in\s+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class Given:
    """A date a question gives a period by. A month's is its last day."""

    day: date
    length: str | None = None  # how long the period ending then is said to be: 3M, 6M, 9M, FY, or YTD
    month: bool = False        # a month, with no day
    inside: bool = False       # something happens then; no period is said to end, nor a balance to stand


def in_words(day: date) -> str:
    return f"{day:%B} {day.day}, {day.year}"


def _as_date(m: re.Match) -> str:
    """9/30/2026, 2026-09-30 or "30 September 2026" as "sep 30, 2026"."""
    if m.group(8):
        return f"{m.group(8)} {m.group(7)}, {m.group(9)}"
    year, month, day = (int(g) for g in (m.group(4, 5, 6) if m.group(4) else m.group(3, 1, 2)))
    if month > 12 >= day:
        month, day = day, month
    return f"{MONTHS[month - 1]} {day}, {2000 + year % 100}" if 1 <= month <= 12 else m.group(0)


def _length(before: str) -> str | None:
    return "3M" if _A_QUARTER.search(before) else "YTD" if _THROUGH.search(before) else None


def dates_in(question: str) -> tuple[list[Given], str]:
    """The dates a question gives a period or a balance by, and the question without any date."""
    question, out = _OTHERWISE.sub(_as_date, question), []

    def add(years: list[str], name: str, day: str | None = None, **how) -> None:
        month = MONTHS.index(name[:3].lower()) + 1
        for year in map(int, years):
            try:
                last = date(year, month, int(day)) if day else date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
            except ValueError:                                   # "June 31, 2026"
                continue
            if last not in (g.day for g in out):
                out.append(Given(last, month=not day, **how))

    for m in _DATE.finditer(question):
        before = question[:m.start()]
        add([m.group(3), *YEAR.findall(m.group(4))], m.group(1), m.group(2), length=_length(before), inside=bool(_ON.search(before)))
    rest = _DATE.sub(lambda m: " " * len(m.group(0)), question)
    for m in _IN_MONTHS.finditer(rest):
        before = rest[:m.start()]
        _between, start, start_year, name, quarter, year, also_quarter, more = m.group(*range(1, 9))
        length = "3M" if quarter or also_quarter else _length(before)
        if start:
            first, last = (MONTHS.index(month[:3].lower()) for month in (start, name))
            if first == last and start_year:                     # "from September 2025 to September 2026": both
                add([start_year], start, inside=True)
            years = int(year) - int(start_year) if start_year else int(first > last)
            # A 52-week quarter starts days before its months do, so it may name four.
            length = {1: "3M", 2: "6M", 3: "9M", 4: "FY"}.get((12 * years + last - first + 1) // 3)
        elif _NOT_A_PERIOD.search(before):
            continue
        add([year, *YEAR.findall(more)], name, length=length, inside=not (start or length or _CLOSES.search(before)))
    return out, _IN_MONTHS.sub(" ", rest)
