"""Search only the filings a question asks about (ROADMAP 4.3).

The facets stage (`backend.facets`) reads the companies and fiscal periods a
question names. `filters_for` turns them into the exact filings to search:

- A period with a company, year and period is that filing: AAPL FY2026 is
  Apple's fiscal 2026 10-K, MSFT Q3 2026 its Q3 10-Q.
- **Q4 has no filing of its own**, so it is that fiscal year's 10-K and Q3 10-Q:
  a flow figure is the year minus nine months (6.1 subtracts), a balance-sheet
  figure is read from the 10-K.
- A year with no period is every filing of that fiscal year.
- A quarter with no year is the newest filing for that quarter.
- A company with no year or period is every filing of that company.
- A comparison names several periods; their filings are searched together.

Fiscal years and periods are each company's own, as stored on every filing
from its cover data (Apple's year ends in September, Microsoft's in June).

When a period matches no filing in the store (a year the index does not hold),
it is left out; when none of them matches anything, the search is not
narrowed at all, as before 4.3, so a question about something not indexed
still gets its nearest excerpts. One case is settled before the search
instead (`outside_index`, NEO R3): when every period the question names is a
fiscal year no stored filing of that company can report, even as a
comparative or an outlook, the question is declined without searching. A store the reader has already narrowed (the
UI's company, year or quarter) is not narrowed again: the reader's choice wins.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend import refusal
from db.store import Filters
from schemas import QueryFacets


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


#: Years a stored filing can still speak to: a 10-K reports the two years
#: before its own beside it (income statement, cash flows), and the newest
#: filing's outlook speaks to the year after it ("2026 production outlook").
YEARS_BEFORE_HELD = 2
YEARS_AFTER_HELD = 1


def outside_index(facets: QueryFacets | None, store) -> str | None:
    """Why no stored filing can speak to the question, or None (NEO, R3).

    Only when every period the question names has a company and a fiscal year,
    the company is in the index, and the year is beyond anything its filings
    report: more than one year after its newest (no outlook reaches that far)
    or more than two years before its oldest (no comparative column reaches
    back that far). Anything nearer, a period without a year, or a company the
    index does not follow is left to the search and the answer model, as 4.3
    leaves it. A store the reader narrowed is left alone, as `filters_for` does.
    """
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
        chosen += [f[0] for f in found if f[0] not in chosen]
    if not chosen:
        return FacetFilter(None, "no stored filing matches the periods asked about")
    return FacetFilter(Filters(accessions=tuple(chosen)), f"{len(chosen)} filing(s) asked about")
