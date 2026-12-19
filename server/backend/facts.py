"""Exact figures for a question, from the filings' XBRL facts (NEO P6, built in 7.3).

Text chunks hold figures, but the model has to read them out of table rows, find
the right column, and tell dollars from shares. Every filing also tags each of
its figures as an XBRL fact (`ingestion.facts`, stored in `facts`): the exact
value and unit, the exact period, the segment. This picks the facts a question is
likely to need and gives them to the answer as excerpts beside the passages,
numbered after them, so a claim can cite one and the numeric verifier (7.3) can
read it like any excerpt.

Which facts: those of the filings the question's filter already chose (4.3), whose
label (the table row it is printed in), concept or segment share words with the
question; scored by how much of the question they cover, and for the period asked
about (a full year, three months, the nine months to date). No model is called.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

from ingestion.chunker import Chunk
from ingestion.facts import concept_words
from utils import config

#: Words that say nothing about which fact: question words, period words, company names.
_STOP = {
    "the", "and", "for", "was", "were", "what", "which", "how", "much", "many", "did", "does", "from", "with", "its",
    "that", "this", "than", "are", "has", "had", "have", "per", "last", "one", "two", "into", "over", "year", "years",
    "fiscal", "quarter", "quarters", "month", "months", "ended", "about", "compare", "compared", "change", "changed",
    "grow", "grew", "growth", "total", "report", "reported", "company", "apple", "microsoft", "walmart", "chevron",
    "johnson", "jpmorgan", "chase", "and", "first", "second", "third", "fourth", "full", "nine", "six", "three",
    "tell", "give", "show", "amount", "value", "figure",
}
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def tokens(text: str, camel: bool = False) -> set[str]:
    """Content words, on their first six letters ("revenues" and "revenue" meet), without question words.

    `camel` splits CamelCase first, for a concept's name ("RevenueFromContract..."); a label or a question is
    read as written, so "iPhone" stays one word.
    """
    text = _CAMEL.sub(" ", text) if camel else text
    return {w.lower()[:6] for w in _WORD.findall(text) if w.lower() not in _STOP and len(w) > 2}


def raw_words(text: str) -> list[str]:
    """Content words as written, lower case: what the database's text search is asked for."""
    seen = []
    for w in _WORD.findall(text):
        w = re.sub(r"[^a-z0-9]", "", w.lower())
        if len(w) > 2 and w not in _STOP and w not in seen:
            seen.append(w)
    return seen


def wants_durations(question: str, periods: list[str | None]) -> set[str]:
    """The period lengths a question is about: "nine months" 9M, a quarter 3M, a year FY.

    A fourth quarter is the year less the nine months, so it wants both. With no word to go on, a
    10-Q period is three months and a 10-K period a full year.
    """
    t = question.lower()
    found = set()
    if re.search(r"nine months|year[- ]to[- ]date|first nine", t):
        found.add("9M")
    if re.search(r"six months|first half|first six", t):
        found.add("6M")
    if re.search(r"three months|third quarter|second quarter|first quarter|\bq[123]\b", t):
        found.add("3M")
    if re.search(r"fourth quarter|\bq4\b", t):
        found |= {"FY", "9M"}
    if re.search(r"fiscal year|full year|\bannual|year ended", t):
        found.add("FY")
    for period in periods:
        if period == "FY":
            found.add("FY")
        elif period == "Q4":
            found |= {"FY", "9M"}
        elif period in ("Q1", "Q2", "Q3") and not found:
            found.add("3M")
    return found


@dataclass
class FactHit:
    """One fact, with the filing it is from and how well it fits the question."""

    id: int
    accession: str
    concept: str
    label: str
    start: date | None
    end: date
    duration: str | None
    unit: str
    value: float
    decimals: int | None
    dimensions: str
    in_table: bool
    ticker: str
    form: str
    fiscal_year: int
    fiscal_period: str
    filing_end: date | None
    score: float = 0.0

    @property
    def segment(self) -> str:
        """"Product Or Service: IPhone" for "ProductOrServiceAxis=IPhoneMember"; empty for the whole company."""
        parts = []
        for pair in filter(None, self.dimensions.split(";")):
            axis, _, member = pair.partition("=")
            parts.append(f"{_CAMEL.sub(' ', axis.removesuffix('Axis'))}: {member.removesuffix('Member')}")
        return "; ".join(parts)

    @property
    def member_words(self) -> str:
        """The segment's members as words, "IPhone" for "...=IPhoneMember", for matching against the question."""
        return " ".join(pair.partition("=")[2].removesuffix("Member") for pair in self.dimensions.split(";") if pair)

    @property
    def period_phrase(self) -> str:
        end = date_words(self.end)
        if self.start is None:
            return f"as of {end}"
        long = f"from {date_words(self.start)} to {end}"
        return {"3M": f"the three months ended {end}", "6M": f"the six months ended {end}",
                "9M": f"the nine months ended {end}", "FY": f"the fiscal year ended {end}"}.get(
                    self.duration or "", f"the period {long}")

    @property
    def shown(self) -> str:
        return show_value(self.value, self.unit, self.decimals)

    @property
    def text(self) -> str:
        """The fact as a sentence, in words a model and the verifier read the way they read a filing's own.

        Dates are written with the month's name, so no day of the month is mistaken for a figure.
        """
        segment = f" Segment: {self.segment}." if self.segment else ""
        return (f"XBRL fact from the {self.ticker} {self.form} for fiscal {self.fiscal_year} {self.period_name}. "
                f"{self.label}, {self.period_phrase}.{segment} Concept {self.concept.split(':')[-1]}. "
                f"Value: {self.shown}.")

    @property
    def period_name(self) -> str:
        return "full year" if self.fiscal_period == "FY" else self.fiscal_period

    def as_chunk(self) -> Chunk:
        """The fact as a retrieved passage: citable like one, and never located in the filing's text."""
        return Chunk(text=self.text, source=f"XBRL fact, {self.ticker} {self.form} fiscal {self.fiscal_year} "
                                              f"{self.period_name}", page=0, chunk_id=f"fact:{self.id}",
                     ticker=self.ticker, accession=self.accession, form=self.form, fiscal_year=self.fiscal_year,
                     fiscal_period=self.fiscal_period, kind="fact")


def date_words(d: date) -> str:
    return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"


def show_value(value: float, unit: str, decimals: int | None) -> str:
    """A fact's value as the filing prints it: 478834000000 at six decimals of millions is "$478,834 million"."""
    magnitude = abs(value)
    if unit == "USD":
        for places, word, size in ((-9, "billion", 1e9), (-6, "million", 1e6), (-3, "thousand", 1e3)):
            if decimals is not None and decimals <= places and magnitude >= size:
                shown = value / size
                return f"${shown:,.0f} {word}" if float(shown).is_integer() else f"${shown:,.1f} {word}"
        return f"${value:,.0f}" if float(value).is_integer() else f"${value:,.2f}"
    if unit == "shares":
        for places, word, size in ((-6, "million", 1e6), (-3, "thousand", 1e3)):
            if decimals is not None and decimals <= places and magnitude >= size:
                return f"{value / size:,.0f} {word} shares"
        return f"{value:,.0f} shares"
    if unit.startswith("USD/"):
        return f"${value:,.2f} per share"
    return f"{value:,.4g} ({unit})"


_SELECT = """
SELECT f.id, f.accession, f.concept, f.label, f.period_start, f.period_end, f.duration, f.unit, f.value, f.decimals,
       f.dimensions, f.in_table, x.ticker, x.form, x.fiscal_year, x.fiscal_period, x.period_end
FROM facts f JOIN filings x USING (accession)
WHERE f.accession = ANY(%s)
  AND to_tsvector('english', f.label || ' ' || regexp_replace(split_part(f.concept, ':', 2), '([a-z])([A-Z])', '\\1 \\2', 'g')
                  || ' ' || regexp_replace(f.dimensions, '([a-z])([A-Z])', '\\1 \\2', 'g'))
      @@ to_tsquery('english', %s)
ORDER BY ts_rank_cd(to_tsvector('english', f.label || ' ' || split_part(f.concept, ':', 2) || ' ' || f.dimensions),
                    to_tsquery('english', %s)) DESC
LIMIT %s
"""


def search(conn, accessions: list[str] | tuple[str, ...], query: str, durations: set[str] | None = None,
           k: int | None = None) -> list[FactHit]:
    """The `k` facts of these filings that best fit `query`, best first. No model is called."""
    k = config.FACT_K if k is None else k
    words = raw_words(query)
    if not accessions or not words or k <= 0:
        return []
    ts = " | ".join(words)
    rows = conn.execute(_SELECT, (list(accessions), ts, ts, config.FACT_CANDIDATES)).fetchall()
    hits = [FactHit(*row) for row in rows]
    wanted = tokens(query)
    if not hits or not wanted:
        return []
    df = {w: 0 for w in wanted}
    parts = []
    for h in hits:
        label, concept, segment = tokens(h.label), tokens(concept_words(h.concept)), tokens(h.member_words)
        parts.append((label, concept, segment))
        for w in wanted & (label | concept | segment):
            df[w] += 1
    idf = {w: math.log((len(hits) + 1) / (n + 1)) + 1 for w, n in df.items()}
    total = sum(idf.values())
    for h, (label, concept, segment) in zip(hits, parts):
        seen = wanted & (label | concept | segment)
        score = sum(idf[w] * (1.2 if w in segment else 1.0 if w in label else 0.6) for w in seen) / total
        own = label or concept
        score *= 0.5 + 0.5 * len(own & wanted) / len(own) if own else 0.5      # a label of the question's own words
        if h.dimensions and not (wanted & segment):
            score *= 0.5                                    # a segment's figure when the question names no segment
        if durations and h.duration is not None:
            score *= 1.25 if h.duration in durations else 0.5
        if h.filing_end is not None and abs((h.end - h.filing_end).days) <= 7:
            score *= 1.2                                    # the filing's own period, not a comparative
        if h.in_table:
            score *= 1.05
        h.score = score
    hits.sort(key=lambda h: -h.score)
    return hits[:k]
