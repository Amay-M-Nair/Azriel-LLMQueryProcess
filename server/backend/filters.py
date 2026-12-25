"""Search only the filings a question asks about (ROADMAP 4.3).

- A period with a company, year and quarter is that filing. **Q4 has no filing of its own**: it is the year's 10-K and
  Q3 10-Q (6.1 subtracts).
- **A period given by its date or month is the filing whose own period ends then** (`dated`): the filings know each
  company's calendar, the model does not. What happened in a month is in its quarter's report and the year's 10-K.
- **"Last quarter" and "the last two years" count from the newest filing** (`latest`), not from the year the model guessed.
- **A year no filing is of** is asked of the newest, or of the first that prints it as an earlier year.
- **A year with no quarter is its 10-K** (`whole_years`). A quarter with no year is the newest one.
- **No date at all is now** (`_now`): the newest 10-K and the 10-Qs since.
- A question the model listed no period for keeps the company and years its own words name (`named`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from backend import refusal
from backend.dates import YEAR, Given, dates_in, in_words
from backend.facets import companies_in
from db.store import Filters
from schemas import AskedPeriod, QueryFacets

#: Raised when the rules for periods change, so that saved answers are not taken for this code's.
VERSION = 2

QUARTERS = ("Q1", "Q2", "Q3")          # those with a 10-Q
Filed = tuple[date, tuple]             # a filing (as `store.filings` lists it), after the day its period ends


@dataclass(frozen=True)
class FacetFilter:
    """The filter applied, or None, and why."""

    filters: Filters | None
    reason: str


#: A 10-K reports the two years before its own beside it, and the newest filing's outlook speaks to the year after.
YEARS_BEFORE_HELD = 2
YEARS_AFTER_HELD = 1


def outside_index(facets: QueryFacets | None, store) -> str | None:
    """Why no stored filing can speak to the question, or None (NEO, R3)."""
    if facets is None or not facets.periods or store.narrowed:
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


# --- The periods a question asks about, settled by its words and the filings' dates --------------------------------

def _once(periods: list[AskedPeriod]) -> list[AskedPeriod]:
    return [p for n, p in enumerate(periods) if p not in periods[:n]]


def _filed(store, ticker: str | None) -> list[Filed]:
    """One company's filings, oldest first."""
    ends = store.period_ends()
    return sorted((ends[f[0]], f) for f in store.filings() if f[1] == ticker and f[0] in ends)


def _period_of(filing: tuple, a_quarter: bool) -> AskedPeriod:
    """The period a filing is of, or the quarter it ends with. One that ends with the year has no filing of its own."""
    _accession, ticker, _form, year, period = filing
    return AskedPeriod(ticker=ticker, fiscal_year=year, fiscal_period="Q4" if a_quarter and period == "FY" else period)


def _steps_back(period: AskedPeriod, read: list[AskedPeriod]) -> list[AskedPeriod]:
    """`period`, and the same one as many years back as the periods `read` are from their latest."""
    last = max((p.fiscal_year for p in read if p.fiscal_year), default=0)
    return [period.model_copy(update={"fiscal_year": period.fiscal_year - (last - (p.fiscal_year or last))}) for p in read]


def _by_company(facets: QueryFacets, store, rule: Callable[[list[AskedPeriod], list[Filed]], list[AskedPeriod]]) -> QueryFacets:
    """`facets` with each company's periods as `rule` has them, given those read and its filings. A rule that changes
    nothing hands back the very list it was given."""
    out, same = [], True
    for ticker in dict.fromkeys(p.ticker for p in facets.periods):
        read = [p for p in facets.periods if p.ticker == ticker]
        ruled = rule(read, _filed(store, ticker))
        same &= ruled is read
        out += read if ruled is read else _once(ruled)
    return facets if same or out == facets.periods else facets.model_copy(update={"periods": out})


#: A 52- or 53-week year ends up to six days from the month's end people name it by.
AROUND_THE_END = timedelta(days=7)
LONGEST_QUARTER = timedelta(days=100)


def _report(given: Given, held: list[Filed]) -> tuple | None:
    """The filing a date names."""
    if not given.inside:
        if not given.month and any((given.day - end).days == 1 for end, _filing in held):
            return None                                          # the day after one period ends, the next starts
        first = given.day.replace(day=1) if given.month else given.day - AROUND_THE_END
        near = [h for h in held if first <= h[0] <= given.day + AROUND_THE_END]
        if near:
            return min(near, key=lambda h: abs(h[0] - given.day))[1]
    if given.month or given.inside:                              # the quarter that holds it
        middle = given.day.replace(day=15) if given.month else given.day
        return next((filing for end, filing in held if middle <= end <= middle + LONGEST_QUARTER), None)
    return None


def dated(question: str, facets: QueryFacets, store) -> QueryFacets:
    """The periods the question gives by date, read from the filings' own dates where the model's reading disagrees.

    What it read from the rest of the question stays: another company's periods, a year named beside the date, and a
    comparison ("than the year before"), moved along with the period it was measured from.
    """
    given, rest = dates_in(question)
    if not given:
        return facets
    elsewhere = {int(year) for year in YEAR.findall(rest)}

    def rule(read, held):
        exact = [_period_of(f, g.length == "3M") for g, f in ((g, _report(g, held)) for g in given) if f]
        if all(p in read for p in exact):
            return read
        kept = [p for p in read if p.fiscal_year in elsewhere]
        if not kept and len(exact) == 1 and len({p.fiscal_period for p in read}) == 1 and all(p.fiscal_year for p in read):
            kept = _steps_back(exact[0], read)
        return exact + kept

    return _by_company(facets, store, rule)


_LATEST = re.compile(r"\b(?:(?:last|latest|newest|current|this|(?:most\s+)?recent(?:ly\s+reported)?)\s+(?:reported\s+|completed\s+|fiscal\s+)*"
                     r"quarter(?:ly)?\b(?!\s+of)|(so\s+far\s+this\s+(?:fiscal\s+)?year|this\s+(?:fiscal\s+)?year\s+so\s+far|year[- ]to[- ]date))",
                     re.IGNORECASE)
_YEARS_AGO = re.compile(r"\b(?:last|past|previous|prior|preceding|this|current|latest|recent)\s+(?:\w+\s+){0,2}years?\b"
                        r"|\byear[- ](?:over|on)[- ]year\b|\byears?\s+(?:ago|earlier|before)\b", re.IGNORECASE)
_A_YEAR = re.compile(rf"{YEAR.pattern}|\bfy\s?'?\d\d|\b(?:[1-4]q|q[1-4]\s?')\s?'?\d\d", re.IGNORECASE)
_NAMES_A_QUARTER = re.compile(r"\bq[1-4]\b|\b(?:first|second|third|fourth)\s+(?:fiscal\s+)?(?:quarter|half)\b|\b(?:three|six|nine)\s+months\b", re.IGNORECASE)


def latest(question: str, facets: QueryFacets, store) -> QueryFacets:
    """Periods counted from the newest filing when the question gives no year: "last quarter", "so far this year", "over
    the last two years", "the third quarter". A year in them is the model's guess, the same whatever was filed since."""
    a_quarter, said = _NAMES_A_QUARTER.search(question), _LATEST.search(question)
    if _A_YEAR.search(question) or not (said or a_quarter or _YEARS_AGO.search(question)):
        return facets
    to_date = bool(said and said.group(1))

    def rule(read, held):
        kinds, last = {p.fiscal_period for p in read}, max((p.fiscal_year for p in read if p.fiscal_year), default=None)
        if held and said and not a_quarter:
            newest = [_period_of(filing, not to_date) for _end, filing in reversed(held)]
            if len(read) == 1 or to_date or len(kinds) == 1 and kinds != {None}:
                return _steps_back(newest[0], read)              # that quarter, and the same one of the years before
            if None not in kinds:
                return newest[:len(read)]                        # "last quarter ... the quarter before"
        if not (held and last):
            return list(read)
        of = {p.fiscal_period if p.fiscal_period in QUARTERS else "FY" for p in read if p.fiscal_year == last}
        ahead = max((filing[3] for _end, filing in held if filing[4] in of), default=last) - last
        return [p.model_copy(update={"fiscal_year": p.fiscal_year and p.fiscal_year + ahead}) for p in read]

    return _by_company(facets, store, rule)


_PART_OF_A_YEAR = re.compile(r"\b(?:quarter|half|halves|months?|interim|q[1-4]\b)|\byear[- ]to[- ]date\b", re.IGNORECASE)


def whole_years(question: str, facets: QueryFacets, store) -> QueryFacets:
    """A year that names no quarter, read as the whole year when the store holds its 10-K. The year's 10-Qs print three
    and nine months of the same line, and those were given for it."""
    if _PART_OF_A_YEAR.search(question):
        return facets
    reported = {(ticker, year) for _accession, held, _form, year, period in store.filings() if period == "FY"
                for ticker in (held, None)}                        # None: no company named, so any company's 10-K
    periods = [p.model_copy(update={"fiscal_period": "FY"})
               if p.fiscal_period is None and (p.ticker, p.fiscal_year) in reported else p for p in facets.periods]
    return facets if periods == facets.periods else facets.model_copy(update={"periods": _once(periods)})


def named(question: str, facets: QueryFacets, store) -> QueryFacets:
    """The companies and years the question's own words give, when the model listed no period at all, as it does for a
    product named without its company. Only years a stored filing is of, so "since 1886" is no period."""
    if facets.periods:
        return facets
    held = {filing[3] for filing in store.filings()}
    tickers = companies_in(question)
    years = [year for year in dict.fromkeys(map(int, YEAR.findall(question))) if year in held]
    periods = [AskedPeriod(ticker=ticker, fiscal_year=year, fiscal_period=None)
               for ticker in tickers or [None] for year in years or [None] if ticker or year]
    return facets.model_copy(update={"periods": periods}) if periods else facets


def settled(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """The periods a question asks about, settled by its own words and by what the filings report. The same object when
    the model read them right."""
    for rule in (named, dated, latest, whole_years) if facets else ():
        facets = rule(question, facets, store)
    return facets


def calendar(facets: QueryFacets | None, store) -> list[str]:
    """When the fiscal periods a question is about ended, one line per company and year, for the split route's planner:
    it had about one date in thirty wrong. A year the question does not give is the newest one held."""
    lines = []
    for p in facets.periods if facets else ():
        held = _filed(store, p.ticker)
        year = p.fiscal_year or max((filing[3] for _end, filing in held), default=None)
        ended = [f"{'the year' if filing[4] == 'FY' else filing[4]} ended {in_words(end)}"
                 for end, filing in held if filing[3] == year]
        if ended:
            lines.append(f"{p.ticker} fiscal {year}: {'; '.join(ended)}")
    return list(dict.fromkeys(lines))


# --- The filings those periods are in ------------------------------------------------------------------------------

_AHEAD = re.compile(r"\b(?:expect|anticipat|forecast|project|plan|budget|target|estimat)\w*|\b(?:outlook|guidance|will)\b", re.IGNORECASE)


def looks_ahead(question: str) -> bool:
    """Whether a question asks for an outlook, which a later report replaces."""
    return bool(_AHEAD.search(question))


def _matches(filing: tuple, p: AskedPeriod) -> bool:
    _accession, ticker, _form, year, period = filing
    return ((not p.ticker or ticker == p.ticker) and (not p.fiscal_year or year == p.fiscal_year)
            and (not p.fiscal_period or period == p.fiscal_period or p.fiscal_period == "Q4" and period in ("FY", "Q3")))


def _now(filings: list[tuple]) -> list[tuple]:
    """Of one company's filings, the newest 10-K and the 10-Qs since; every one while there is no 10-K."""
    newest = max((f[3] for f in filings if f[4] == "FY"), default=0)
    return [f for f in filings if f[3] > newest or (f[3] == newest and f[4] == "FY")]


def filters_for(facets: QueryFacets | None, store, question: str = "", nearest: bool = True) -> FacetFilter:
    """The filings `facets` point to in `store`, as a Filters of accessions. `nearest`: a period no filing is of is asked
    of those that speak to it."""
    if facets is None or not facets.periods:
        return FacetFilter(None, "the question names no company or period")
    if store.narrowed:
        return FacetFilter(None, "the reader chose the filings")
    filings, inside = store.filings(), any(g.inside for g in dates_in(question)[0])
    chosen: dict[str, None] = {}
    for p in facets.periods:
        if not (p.ticker or p.fiscal_year or p.fiscal_period):
            continue
        found, own = [f for f in filings if _matches(f, p)], [f for f in filings if f[1] == p.ticker]
        if not p.fiscal_year:
            newest = max((f[3] for f in found), default=None)
            found = [f for f in found if f[3] == newest] if p.fiscal_period else _now(found)
        elif own:
            if not found and nearest:
                if p.fiscal_year < min(f[3] for f in own):       # the first to print it as an earlier year
                    same = [f for f in own if f[4] == (p.fiscal_period if p.fiscal_period in QUARTERS else "FY")]
                    found = [min(same or own, key=lambda f: f[3])]
                elif not any(_matches(f, o) for o in facets.periods if o.ticker == p.ticker for f in own):
                    found = _now(own)
            elif found and not p.fiscal_period and looks_ahead(question) and all(f[4] != "FY" for f in found):
                found = _now(own)                                # the year under way: the last 10-K has an outlook for it too
            if inside:                                           # told again in the year's 10-K; until then, in the newest
                found = found + ([f for f in own if f[3] == p.fiscal_year and f[4] == "FY"] or _now(own))
        chosen.update(dict.fromkeys(f[0] for f in found))
    if not chosen:
        return FacetFilter(None, "no stored filing matches the periods asked about")
    return FacetFilter(Filters(accessions=tuple(chosen)), f"{len(chosen)} filing(s) asked about")
