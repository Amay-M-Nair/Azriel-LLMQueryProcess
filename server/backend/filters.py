"""Search only the filings a question asks about (ROADMAP 4.3).

- A period with a company, year and quarter is that filing. **Q4 has no filing of its own**: it is the year's 10-K and
  Q3 10-Q (6.1 subtracts).
- **A period given by its date is the filing whose own period ends then** (`dated`): the filings know each company's
  calendar, the model does not.
- **A year with no quarter is its 10-K** (`whole_years`). A quarter with no year is the newest one.
- **No date at all is now** (`_now`): the newest 10-K and the 10-Qs since.
- A question the model listed no period for keeps the company and years its own words name (`named`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from backend import refusal
from db.store import Filters
from schemas import AskedPeriod, QueryFacets
from utils import config

#: Raised when the rules for periods change, so that saved answers are not taken for this code's.
VERSION = 1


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
#: "September 30, 2026", "Sept. 30, 2026 and 2025" (the same day of each year), "30 September 2026".
_DATE = re.compile(rf"\b(?:{_MONTH}\s+{_DAY},?\s+{_YEAR}((?:(?:\s*,\s*|,?\s+(?:and|or|to|with|versus|vs\.?)\s+){_YEAR}\b)*)"
                   rf"|{_DAY}\s+{_MONTH},?\s+{_YEAR})\b", re.IGNORECASE)
#: An event happens "on" a day; a period ends, and a balance stands, "as of", "at" or "ended" one.
_EVENT = re.compile(r"(?<!ended )(?<!ending )\bon\s+$", re.IGNORECASE)
_A_QUARTER = re.compile(r"(?:quarter|three[- ]months?(?: period)?),?\s+(?:that\s+)?end(?:ed|ing)\s+(?:on\s+)?$", re.IGNORECASE)
#: A 52- or 53-week year ends up to six days from the month's end people name it by.
DAYS_FROM_PERIOD_END = 7


def dates_in(question: str) -> list[tuple[date, bool]]:
    """The dates a question gives a period or a balance by, each with whether a quarter is said to end there."""
    out: list[tuple[date, bool]] = []
    for m in _DATE.finditer(question):
        before = question[:m.start()]
        if _EVENT.search(before):
            continue
        month, day = (m.group(1), m.group(2)) if m.group(1) else (m.group(7), m.group(6))
        years = [m.group(3), *re.findall(_YEAR, m.group(4) or "")] if m.group(1) else [m.group(8)]
        for year in years:
            try:
                found = date(int(year), _MONTHS.index(month[:3].lower()) + 1, int(day))
            except ValueError:                                   # "June 31, 2026"
                continue
            if found not in (d for d, _ in out):
                out.append((found, bool(_A_QUARTER.search(before))))
    return out


def dated(question: str, facets: QueryFacets | None, store) -> QueryFacets | None:
    """`facets`, with the periods the question gives by date read from the filings' own dates, when the model's reading
    disagrees with them.

    What it read from the rest of the question stays: another company's periods, a year named beside the date, and a
    comparison ("than the year before"), moved along with the period it was measured from.
    """
    if facets is None or not hasattr(store, "period_ends"):
        return facets
    given = dates_in(question)
    if not given:
        return facets
    ends = store.period_ends()
    elsewhere = {int(y) for y in re.findall(rf"\b{_YEAR}\b", _DATE.sub(" ", question))}
    periods, changed = [], False
    for ticker in dict.fromkeys(p.ticker for p in facets.periods):
        read = [p for p in facets.periods if p.ticker == ticker]
        held = [(ends[f[0]], f) for f in store.filings() if ticker and f[1] == ticker and f[0] in ends]
        exact: list[AskedPeriod] = []
        for day, quarter in given:
            if held:
                end, filing = min(held, key=lambda h: abs((h[0] - day).days))
                if abs((end - day).days) <= DAYS_FROM_PERIOD_END:
                    # A quarter that ends with the year has no filing of its own.
                    exact.append(AskedPeriod(ticker=ticker, fiscal_year=filing[3],
                                             fiscal_period="Q4" if quarter and filing[4] == "FY" else filing[4]))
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
    return whole_years(question, dated(question, named(question, facets, store), store), store)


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


def filters_for(facets: QueryFacets | None, store) -> FacetFilter:
    """The filings `facets` point to in `store`, as a Filters of accessions."""
    if facets is None or not facets.periods:
        return FacetFilter(None, "the question names no company or period")
    if not hasattr(store, "filings"):
        return FacetFilter(None, "the store cannot filter")
    if store.narrowed:
        return FacetFilter(None, "the reader chose the filings")
    filings = store.filings()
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
        chosen += [f[0] for f in found if f[0] not in chosen]
    if not chosen:
        return FacetFilter(None, "no stored filing matches the periods asked about")
    return FacetFilter(Filters(accessions=tuple(chosen)), f"{len(chosen)} filing(s) asked about")
