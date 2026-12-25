"""Search only the filings a question asks about (ROADMAP 4.3).

- A period with a company, year and quarter is that filing. **Q4 has no filing of its own**: it is the year's 10-K and
  Q3 10-Q (6.1 subtracts).
- **A period given by its date, or by a month, is the filing whose own period ends then** (`dated`): the filings know each
  company's calendar, the model does not. What happened in a month is in the report of its quarter and the year's 10-K.
- **"Last quarter" and "the last two years" count from the newest filing** (`latest`), not from the year the model guessed.
- **A year no filing is of is asked of those that speak to it** (`_speak_to`): the newest, or the first that prints it as
  an earlier year. An outlook for the year under way is in the last 10-K too.
- **A year with no quarter is its 10-K** (`whole_years`). A quarter with no year is the newest one.
- **No date at all is now** (`_now`): the newest 10-K and the 10-Qs since.
- A question the model listed no period for keeps the company and years its own words name (`named`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from backend import refusal
from db.store import Filters
from schemas import AskedPeriod, QueryFacets
from utils import config

#: Raised when the rules for periods change, so that saved answers are not taken for this code's.
VERSION = 2


@dataclass(frozen=True)
class FacetFilter:
    """The filter applied, or None, and why."""

    filters: Filters | None
    reason: str


def _matches(filing: tuple, ticker, year, period) -> bool:
    _accession, f_ticker, _form, f_year, f_period = filing
    if ticker and f_ticker != ticker:
        return False
    if year and f_year != year:
        return False
    if period == "Q4":
        return f_period in ("FY", "Q3")
    return not period or f_period == period


#: A 10-K reports the two years before its own beside it, and the newest filing's outlook speaks to the year after.
YEARS_BEFORE_HELD = 2
YEARS_AFTER_HELD = 1


def outside_index(facets: QueryFacets | None, store) -> str | None:
    """Why no stored filing can speak to the question, or None (NEO, R3)."""
    if facets is None or not facets.periods:
        return None
    if not hasattr(store, "filings") or store.narrowed:
        return None
    years: dict[str, list[int]] = {}
    for _accession, ticker, _form, year, _period in store.filings():
        years.setdefault(ticker, []).append(year)
    for p in facets.periods:
        if not (p.ticker and p.fiscal_year) or p.ticker not in years:
            return None
        if min(years[p.ticker]) - YEARS_BEFORE_HELD <= p.fiscal_year <= max(years[p.ticker]) + YEARS_AFTER_HELD:
            return None
    tickers = sorted({p.ticker for p in facets.periods})
    held = ", ".join(f"{t} for fiscal {min(years[t])}-{max(years[t])}" for t in tickers)
    asked = ", ".join(sorted({f"{p.ticker} fiscal {p.fiscal_year}" for p in facets.periods}))
    return f"{refusal.OPENING}: the index holds {held}, and none of them reports {asked}."


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_DAY, _YEAR = r"(\d{1,2})(?:st|nd|rd|th)?", r"((?:19|20)\d\d)"
_MORE_YEARS = rf"((?:(?:\s*,\s*|,?\s+(?:and|or|to|with|versus|vs\.?)\s+){_YEAR}\b)*)"
#: "September 30, 2026", "Sept. 30, 2026 and 2025" (the same day of each year), "30 September 2026".
_DATE = re.compile(rf"\b(?:{_MONTH}\s+{_DAY},?\s+{_YEAR}{_MORE_YEARS}|{_DAY}\s+{_MONTH},?\s+{_YEAR})\b", re.IGNORECASE)
#: "September 2026", "the September 2026 quarter", "the September quarter of 2026 and 2025".
_MONTH_ALONE = re.compile(rf"\b{_MONTH}(\s+quarter)?(?:,?\s+|\s+(?:of|in)\s+){_YEAR}(\s+quarter)?{_MORE_YEARS}\b", re.IGNORECASE)
_NUMERIC = re.compile(r"\b(?:(\d{1,2})/(\d{1,2})/((?:20)?\d\d)|(20\d\d)-(\d\d)-(\d\d))\b")
#: Something happens "on" a day; a period ends, and a balance stands, "as of", "at" or "ended" one.
_ON = re.compile(r"(?<!ended )(?<!ending )\bon\s+$", re.IGNORECASE)
_THROUGH = re.compile(r"\bthrough\s+(?:the\s+end\s+of\s+)?$", re.IGNORECASE)
_A_QUARTER = re.compile(r"(?:quarter|three[- ]months?(?: period)?),?\s+(?:that\s+)?end(?:ed|ing)\s+(?:on\s+|in\s+)?$", re.IGNORECASE)
_CLOSES = re.compile(r"(?:\b(?:as of|as at|at|ended|ending|end of|through)|\b(?:year|quarter|months) to)\s+(?:the\s+)?(?:end of\s+|in\s+)?$", re.IGNORECASE)
_PART = r"(?:early|mid|late)[\s-]+"
_TO = r"\s*(-|\u2013|\u2014|(?:to|through|thru|until|till|and)\b)\s*"
#: "From July to September 2026": what stands before the month a range ends in, and after one it starts in.
_FROM_MONTH = re.compile(rf"(between\s+)?(?:{_PART})?\b{_MONTH}(?:,?\s+{_YEAR})?{_TO}(?:{_PART})?$", re.IGNORECASE)
_TO_MONTH = re.compile(rf"{_TO}(?:{_PART})?{_MONTH}\b", re.IGNORECASE)
_BETWEEN = re.compile(rf"\bbetween\s+(?:{_PART})?$", re.IGNORECASE)
#: Before a month these name no period to look up: "since March 2026", "notes due May 2030".
_NOT_A_PERIOD = re.compile(r"\b(?:since|after|before|until|till|by|due|(?:matur|expir)\w+)\s+(?:in\s+)?$", re.IGNORECASE)
#: A 52- or 53-week year ends up to six days from the month's end people name it by.
DAYS_FROM_PERIOD_END = 7
LONGEST_QUARTER = 100


@dataclass(frozen=True)
class Given:
    """A date a question gives a period by. A month's is its last day."""

    day: date
    length: str | None = None  # how long the period ending then is said to be: 3M, 6M, 9M, FY, or YTD
    month: bool = False        # a month, with no day
    inside: bool = False       # something happens then; no period is said to end, nor a balance to stand


def _worded(m: re.Match) -> str:
    """9/30/2026 or 2026-09-30 as "sep 30, 2026"."""
    year, month, day = (int(g) for g in (m.group(4, 5, 6) if m.group(4) else m.group(3, 1, 2)))
    if month > 12 >= day:
        month, day = day, month
    return f"{_MONTHS[month - 1]} {day}, {2000 + year % 100}" if 1 <= month <= 12 else m.group(0)


def dates_in(question: str) -> tuple[list[Given], str]:
    """The dates a question gives a period or a balance by, and the question without any date."""
    question, out = _NUMERIC.sub(_worded, question), []

    def add(year: str, name: str, day: str | None, **how) -> None:
        y, m = int(year), _MONTHS.index(name[:3].lower()) + 1
        try:
            found = Given(date(y, m, int(day)) if day else date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1), **how)
        except ValueError:                                       # "June 31, 2026"
            return
        if found.day not in (g.day for g in out):
            out.append(found)

    def length_to(before: str) -> str | None:
        return "3M" if _A_QUARTER.search(before) else "YTD" if _THROUGH.search(before) else None

    for m in _DATE.finditer(question):
        before = question[:m.start()]
        month, day = (m.group(1), m.group(2)) if m.group(1) else (m.group(7), m.group(6))
        for year in [m.group(3), *re.findall(_YEAR, m.group(4) or "")] if m.group(1) else [m.group(8)]:
            add(year, month, day, length=length_to(before), inside=bool(_ON.search(before)))
    rest = _DATE.sub(lambda m: " " * len(m.group(0)), question)
    for m in _MONTH_ALONE.finditer(rest):
        before = rest[:m.start()]
        until, since = _TO_MONTH.match(rest, m.end()), _FROM_MONTH.search(before)
        since = since if since and (since.group(4).lower() != "and" or since.group(1)) else None
        if _NOT_A_PERIOD.search(before) and not since:
            continue
        if until and until.group(2)[:3].lower() != m.group(1)[:3].lower() and (until.group(1).lower() != "and" or _BETWEEN.search(before)):
            continue                                             # where a range starts, no period ends
        length = "3M" if m.group(2) or m.group(4) else length_to(before)
        closes = bool(length or _CLOSES.search(before))
        if since:
            last, first = (_MONTHS.index(name[:3].lower()) for name in (m.group(1), since.group(2)))
            years = int(m.group(3)) - int(since.group(3)) if since.group(3) else int(first > last)
            # A 52-week quarter starts days before its months do, so it may name four.
            length, closes = {1: "3M", 2: "6M", 3: "9M", 4: "FY"}.get((12 * years + last - first + 1) // 3), True
        for year in [m.group(3), *re.findall(_YEAR, m.group(5) or "")]:
            add(year, m.group(1), None, length=length, month=True, inside=not closes)
    return out, _MONTH_ALONE.sub(" ", rest)


def _report(given: Given, held: list[tuple[date, tuple]]) -> tuple | None:
    """Of one company's filings, each with the day its period ends, the one a date names."""
    after = timedelta(days=DAYS_FROM_PERIOD_END)
    if not given.inside:
        first = given.day.replace(day=1) if given.month else given.day - after
        if not given.month and any((given.day - h[0]).days == 1 for h in held):
            return None                                          # the day after one period ends, the next starts
        near = [h for h in held if first <= h[0] <= given.day + after]
        if near:
            return min(near, key=lambda h: abs(h[0] - given.day))[1]
    if given.month or given.inside:                              # the quarter that holds it
        middle = given.day.replace(day=15) if given.month else given.day
        later = [h for h in held if middle <= h[0] <= middle + timedelta(days=LONGEST_QUARTER)]
        if later:
            return min(later, key=lambda h: h[0])[1]
    return None


def dated(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """`facets`, with the periods the question gives by date read from the filings' own dates, when the model's reading
    disagrees with them.

    What it read from the rest of the question stays: another company's periods, a year named beside the date, and a
    comparison ("than the year before"), moved along with the period it was measured from.
    """
    if facets is None or not hasattr(store, "period_ends"):
        return facets
    given, rest = dates_in(question)
    if not given:
        return facets
    ends = store.period_ends()
    elsewhere = {int(y) for y in re.findall(rf"\b{_YEAR}\b", rest)}
    periods, changed = [], False
    for ticker in dict.fromkeys(p.ticker for p in facets.periods):
        read = [p for p in facets.periods if p.ticker == ticker]
        held = [(ends[f[0]], f) for f in store.filings() if ticker and f[1] == ticker and f[0] in ends]
        # A quarter that ends with the year has no filing of its own.
        exact = [AskedPeriod(ticker=ticker, fiscal_year=f[3], fiscal_period="Q4" if g.length == "3M" and f[4] == "FY" else f[4])
                 for g, f in ((g, _report(g, held)) for g in given) if f]
        if not exact or all(p in read for p in exact):
            periods += read
            continue
        changed = True
        kept = [p for p in read if p.fiscal_year in elsewhere]
        if not kept and len(exact) == 1 and len({p.fiscal_period for p in read}) == 1 and all(p.fiscal_year for p in read):
            newest = max(p.fiscal_year for p in read)            # "than the year before": the same step back
            kept = [exact[0].model_copy(update={"fiscal_year": exact[0].fiscal_year - (newest - p.fiscal_year)})
                    for p in read if p.fiscal_year != newest]
        periods += [p for n, p in enumerate(exact + kept) if p not in (exact + kept)[:n]]
    return facets.model_copy(update={"periods": periods}) if changed else facets


_LATEST = re.compile(r"\b(?:(?:last|latest|newest|current|this|(?:most\s+)?recent(?:ly\s+reported)?)\s+(?:reported\s+|completed\s+|fiscal\s+)*"
                     r"quarter(?:ly)?\b(?!\s+of)|(so\s+far\s+this\s+(?:fiscal\s+)?year|this\s+(?:fiscal\s+)?year\s+so\s+far|year[- ]to[- ]date))",
                     re.IGNORECASE)
_YEARS_AGO = re.compile(r"\b(?:last|past|previous|prior|preceding|this|current|latest|recent)\s+(?:\w+\s+){0,2}years?\b"
                        r"|\byear[- ](?:over|on)[- ]year\b|\byears?\s+(?:ago|earlier|before)\b", re.IGNORECASE)
_A_YEAR = re.compile(rf"\b{_YEAR}\b|\bfy\s?'?\d\d|\b(?:[1-4]q|q[1-4]\s?')\s?'?\d\d", re.IGNORECASE)
_NAMES_A_QUARTER = re.compile(r"\bq[1-4]\b|\b(?:first|second|third|fourth)\s+(?:fiscal\s+)?(?:quarter|half)\b|\b(?:three|six|nine)\s+months\b", re.IGNORECASE)


def latest(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """`facets`, counted from the newest filing when the question gives no year: "last quarter", "so far this year", "over
    the last two years", "the third quarter". A year in them is then the model's guess, and it guessed the same ones
    whatever had been filed since."""
    named_quarter, said = _NAMES_A_QUARTER.search(question), _LATEST.search(question)
    if (facets is None or _A_YEAR.search(question) or not (said or named_quarter or _YEARS_AGO.search(question))
            or not hasattr(store, "period_ends")):
        return facets
    ends, periods = store.period_ends(), []
    for ticker in dict.fromkeys(p.ticker for p in facets.periods):
        read = [p for p in facets.periods if p.ticker == ticker]
        held = sorted((f for f in store.filings() if ticker and f[1] == ticker and f[0] in ends), key=lambda f: ends[f[0]], reverse=True)
        kinds, last = {p.fiscal_period for p in read}, max((p.fiscal_year for p in read if p.fiscal_year), default=None)
        to_date = bool(said and said.group(1))
        # A quarter that ends with the year has no filing of its own.
        at = [(f[3], "Q4" if f[4] == "FY" and not to_date else f[4]) for f in held]
        if held and said and not named_quarter and (len(read) == 1 or to_date or len(kinds) == 1 and kinds != {None}):
            year, period = at[0]                                 # that quarter, and the same one of the years before
            at = [(year - (last - p.fiscal_year if p.fiscal_year else 0), period) for p in read]
        elif held and said and not named_quarter and None not in kinds:
            at = at[:len(read)]                                  # "last quarter ... the quarter before"
        elif held and last:
            of = {p.fiscal_period if p.fiscal_period in ("Q1", "Q2", "Q3") else "FY" for p in read if p.fiscal_year == last}
            ahead = max((f[3] for f in held if f[4] in of), default=last) - last
            at = [(p.fiscal_year and p.fiscal_year + ahead, p.fiscal_period) for p in read]
        else:
            at = [(p.fiscal_year, p.fiscal_period) for p in read]
        periods += [AskedPeriod(ticker=ticker, fiscal_year=y, fiscal_period=q) for y, q in dict.fromkeys(at)]
    return facets if periods == facets.periods else facets.model_copy(update={"periods": periods})


_PART_OF_A_YEAR = re.compile(r"\b(?:quarter|half|halves|months?|interim|q[1-4]\b)|\byear[- ]to[- ]date\b", re.IGNORECASE)


def whole_years(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """`facets`, with a year that names no quarter read as the whole year when the store holds its 10-K. The year's
    10-Qs print three and nine months of the same line, and those were given for it."""
    if facets is None or not hasattr(store, "filings") or _PART_OF_A_YEAR.search(question):
        return facets
    reported = {(ticker, year) for _accession, held, _form, year, period in store.filings() if period == "FY"
                for ticker in (held, None)}                        # None: no company named, so any company's 10-K
    periods = [p.model_copy(update={"fiscal_period": "FY"})
               if p.fiscal_period is None and (p.ticker, p.fiscal_year) in reported else p for p in facets.periods]
    if periods == facets.periods:
        return facets
    return facets.model_copy(update={"periods": [p for n, p in enumerate(periods) if p not in periods[:n]]})


def named(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """`facets`, with the companies and years the question's own words give when the model listed no period at all, as
    it does for a product named without its company. Only years a stored filing is of, so "since 1886" is no period."""
    if facets is None or facets.periods or not hasattr(store, "filings"):
        return facets
    held = {year for _accession, _ticker, _form, year, _period in store.filings()}
    tickers = [ticker for ticker, names in config.COMPANY_NAMES.items()
               if any(re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE) for name in names)]
    years = [year for year in dict.fromkeys(int(y) for y in re.findall(rf"\b{_YEAR}\b", question)) if year in held]
    periods = [AskedPeriod(ticker=ticker, fiscal_year=year, fiscal_period=None)
               for ticker in tickers or [None] for year in years or [None] if ticker or year]
    return facets.model_copy(update={"periods": periods}) if periods else facets


def settled(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """The periods a question asks about, settled by its own words and by what the filings report."""
    return whole_years(question, latest(question, dated(question, named(question, facets, store), store), store), store)


def calendar(facets: QueryFacets | None, store) -> list[str]:
    """When the fiscal periods a question is about ended, one line per company and year, for the split route's planner:
    it had about one date in thirty wrong. A year the question does not give is the newest one held."""
    if facets is None or not hasattr(store, "period_ends"):
        return []
    ends, lines = store.period_ends(), []
    held: dict[tuple[str, int], list[tuple[date, str]]] = {}
    for accession, ticker, _form, year, period in store.filings():
        if accession in ends:
            held.setdefault((ticker, year), []).append((ends[accession], period))
    for p in facets.periods:
        year = p.fiscal_year or max((y for t, y in held if t == p.ticker), default=None)
        if periods := sorted(held.get((p.ticker, year), [])):
            line = f"{p.ticker} fiscal {year}: " + "; ".join(
                f"{'the year' if period == 'FY' else period} ended {end:%B} {end.day}, {end.year}" for end, period in periods)
            if line not in lines:
                lines.append(line)
    return lines


def _now(filings: list[tuple]) -> list[tuple]:
    """Of one company's filings, the newest 10-K and the 10-Qs since; every one while there is no 10-K."""
    years = [f[3] for f in filings if f[4] == "FY"]
    return [f for f in filings if f[3] > max(years) or (f[3] == max(years) and f[4] == "FY")] if years else filings


_AHEAD = re.compile(r"\b(?:expect|anticipat|forecast|project|plan|budget|target|estimat)\w*|\b(?:outlook|guidance|will)\b", re.IGNORECASE)


def looks_ahead(question: str) -> bool:
    """Whether a question asks for an outlook, which a later report replaces."""
    return bool(_AHEAD.search(question))


def _speak_to(filings: list[tuple], year: int, period: str | None) -> list[tuple]:
    """Of one company's filings, those that speak to a year none of them is of: before the first, the first that prints
    it as an earlier year; after the last, the newest."""
    if year >= min(f[3] for f in filings):
        return _now(filings)
    same = [f for f in filings if f[4] == (period if period in ("Q1", "Q2", "Q3") else "FY")]
    return [min(same or filings, key=lambda f: f[3])]


def filters_for(facets: QueryFacets | None, store, question: str = "", nearest: bool = True) -> FacetFilter:
    """The filings `facets` point to in `store`, as a Filters of accessions. `nearest`: a period no filing is of is asked
    of those that speak to it."""
    if facets is None or not facets.periods:
        return FacetFilter(None, "the question names no company or period")
    if not hasattr(store, "filings"):
        return FacetFilter(None, "the store cannot filter")
    if store.narrowed:
        return FacetFilter(None, "the reader chose the filings")
    filings = store.filings()
    inside = any(g.inside for g in dates_in(question)[0])
    chosen: list[str] = []
    for p in facets.periods:
        if not (p.ticker or p.fiscal_year or p.fiscal_period):
            continue
        found = [f for f in filings if _matches(f, p.ticker, p.fiscal_year, p.fiscal_period)]
        if p.fiscal_period and not p.fiscal_year and found:
            newest = max(f[3] for f in found)            # a quarter with no year: the newest
            found = [f for f in found if f[3] == newest]
        if not (p.fiscal_period or p.fiscal_year):
            found = _now(found)
        own = [f for f in filings if f[1] == p.ticker]
        if own and p.fiscal_year:
            others = any(_matches(f, o.ticker, o.fiscal_year, o.fiscal_period) for o in facets.periods if o.ticker == p.ticker for f in own)
            under_way = found and not p.fiscal_period and not any(f[4] == "FY" for f in found)
            unfiled = nearest and not found and (not others or p.fiscal_year < min(f[3] for f in own))
            if unfiled or (under_way and looks_ahead(question)):
                found = _speak_to(own, p.fiscal_year, p.fiscal_period)
        if own and inside and p.fiscal_year:         # what happened is told again in the year's 10-K; until then, in the newest
            the_10k = [f for f in own if f[3] == p.fiscal_year and f[4] == "FY"]
            found += [f for f in the_10k or _now(own) if f not in found]
        chosen += [f[0] for f in found if f[0] not in chosen]
    if not chosen:
        return FacetFilter(None, "no stored filing matches the periods asked about")
    return FacetFilter(Filters(accessions=tuple(chosen)), f"{len(chosen)} filing(s) asked about")
