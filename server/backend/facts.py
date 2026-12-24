"""Exact figures for a question, from the filings' XBRL facts (NEO P6, built with 7.3).

Passages hold figures, but the answer model has to find the right row and column in
them and tell dollars from shares. Every filing also tags each figure as an XBRL fact
(`ingestion.facts`, stored in `facts`): its exact value, unit, period and segment. This
picks the facts a question is likely to need from the filings its filter already chose
(4.3, or each step's on the split route, 6.1), and adds them to the passages as
excerpts the answer can cite. The numeric verifier (7.3) reads a fact like any excerpt,
with its exact period. No model is called.

How a fact is picked:
- the database's text search over its label, concept and segment words (one indexed
  expression, `008_facts_search_index.sql`) gives `config.FACT_CANDIDATES` candidates;
- each is scored by how much of the question its words cover (rare words count more,
  a segment's name most), whether its label is made of the question's own words (so
  "Net income" beats "Adjustment included in net income"), whether its period is the
  one asked about, whether it is the filing's own period rather than a comparative, and
  a segment's figure counts only when the question names the segment.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

from ingestion.chunker import Chunk
from ingestion.facts import concept_words
from utils import config

#: Question words, period words and company names: they say nothing about which fact.
STOP = {
    "the", "and", "for", "was", "were", "what", "which", "how", "much", "many", "did", "does", "from", "with", "its",
    "that", "this", "than", "are", "has", "had", "have", "per", "last", "one", "two", "into", "over", "year", "years",
    "fiscal", "quarter", "quarters", "month", "months", "ended", "about", "compare", "compared", "change", "changed",
    "grow", "grew", "growth", "total", "report", "reported", "company", "first", "second", "third", "fourth", "full",
    "nine", "six", "three", "tell", "give", "show", "amount", "value", "figure", "between",
    "chase", "corporation", "corp", "inc", "co",                 # the rest of a company's name
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december",                                                  # a date is the period's, matched by duration
} | {word.lower() for names in config.COMPANY_NAMES.values() for name in names for word in name.split()}
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def words(text: str) -> list[str]:
    """Content words as written, lower case, once each, in order: what the text search is asked for."""
    out = []
    for w in _WORD.findall(text):
        w = w.lower()
        if len(w) > 2 and w not in STOP and w not in out:
            out.append(w)
    return out


def tokens(text: str, camel: bool = False) -> set[str]:
    """Content words on their first six letters ("revenues" meets "revenue"). `camel` splits CamelCase first,
    for a concept or a member; a label or a question is read as written, so "iPhone" stays one word."""
    return {w[:6] for w in words(_CAMEL.sub(" ", text) if camel else text)}


def wants_durations(question: str, periods: list[str | None]) -> set[str]:
    """The period lengths a question is about: "nine months" 9M, a quarter 3M, a year FY. A fourth quarter is
    the year less the nine months, so it wants both. With no words to go on, a quarter is three months."""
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
    if re.search(r"fiscal year|full year|\bannual\b|year ended", t):
        found.add("FY")
    for period in periods:
        if period == "FY":
            found.add("FY")
        elif period == "Q4":
            found |= {"FY", "9M"}
        elif period in ("Q1", "Q2", "Q3") and not found:
            found.add("3M")
    return found


def date_words(d: date) -> str:
    return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"


def show_value(value: float, unit: str, decimals: int | None) -> str:
    """A fact's value as a filing prints it: 478834000000 tagged to millions is "$478,834 million"; a negative
    one is "-$57 million"."""
    sign, size = ("-" if value < 0 else ""), abs(value)
    if unit == "USD":
        for places, word, step in ((-9, "billion", 1e9), (-6, "million", 1e6), (-3, "thousand", 1e3)):
            if decimals is not None and decimals <= places and size >= step:
                shown = size / step
                return f"{sign}${shown:,.0f} {word}" if shown.is_integer() else f"{sign}${shown:,.1f} {word}"
        return f"{sign}${size:,.0f}" if size.is_integer() else f"{sign}${size:,.2f}"
    if unit == "shares":
        for places, word, step in ((-6, "million", 1e6), (-3, "thousand", 1e3)):
            if decimals is not None and decimals <= places and size >= step:
                return f"{sign}{size / step:,.0f} {word} shares"
        return f"{sign}{size:,.0f} shares"
    if unit.startswith("USD/"):
        return f"{sign}${size:,.2f} per share"
    return f"{value:,.4g} ({unit})"


@dataclass
class FactHit:
    """One fact, the filing it is from, and how well it fits the question."""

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
    rank: float = 0.0
    score: float = 0.0

    @property
    def members(self) -> list[tuple[str, str]]:
        return [tuple(pair.split("=", 1)) for pair in self.dimensions.split(";") if "=" in pair]

    @property
    def segment(self) -> str:
        """"Product Or Service: IPhone" for "ProductOrServiceAxis=IPhoneMember"; empty for the whole company."""
        return "; ".join(f"{_CAMEL.sub(' ', axis.removesuffix('Axis'))}: {member.removesuffix('Member')}"
                         for axis, member in self.members)

    @property
    def member_words(self) -> str:
        return " ".join(member.removesuffix("Member") for _axis, member in self.members)

    @property
    def period_phrase(self) -> str:
        end = date_words(self.end)
        if self.start is None:
            return f"as of {end}"
        return {"3M": f"the three months ended {end}", "6M": f"the six months ended {end}",
                "9M": f"the nine months ended {end}", "FY": f"the fiscal year ended {end}"}.get(
                    self.duration or "", f"the period from {date_words(self.start)} to {end}")

    @property
    def scale(self) -> str:
        """The scale its value is written in (`show_value`), by the name the calculator uses."""
        for places, name, step in ((-9, "billions", 1e9), (-6, "millions", 1e6), (-3, "thousands", 1e3)):
            if self.unit in ("USD", "shares") and self.decimals is not None and self.decimals <= places and abs(self.value) >= step:
                return name if name != "billions" or self.unit == "USD" else "millions"
        return "units"

    @property
    def shown(self) -> str:
        """Its value in words. The standard counts an increase as positive in every "IncreaseDecreaseIn..." concept, and
        a cash flow statement prints the same line as "decrease (increase)", so a change says which way it went: a
        bare figure was read as a decrease (Chevron's working capital)."""
        if self.value and self.concept.split(":")[-1].startswith("IncreaseDecreaseIn"):
            return f"{'an increase' if self.value > 0 else 'a decrease'} of {show_value(abs(self.value), self.unit, self.decimals)}"
        return show_value(self.value, self.unit, self.decimals)

    @property
    def filing_period(self) -> str:
        return "full year" if self.fiscal_period == "FY" else self.fiscal_period

    @property
    def text(self) -> str:
        """The fact as the answer and the verifier read it. Dates are in words, so no day is taken for a figure."""
        segment = f" Segment: {self.segment}." if self.segment else ""
        return (f"XBRL fact from the {self.ticker} {self.form} for fiscal {self.fiscal_year} {self.filing_period}: "
                f"{self.label}. Period: {self.period_phrase}.{segment} Concept: {self.concept.split(':')[-1]}. "
                f"Value: {self.shown}.")

    def as_chunk(self) -> Chunk:
        """The fact as a retrieved passage: citable like one, and never located in the filing's text."""
        return Chunk(text=self.text, source=f"XBRL fact, {self.ticker} {self.form} fiscal {self.fiscal_year} "
                                              f"{self.filing_period}", page=0, chunk_id=f"fact:{self.id}",
                     ticker=self.ticker, accession=self.accession, form=self.form, fiscal_year=self.fiscal_year,
                     fiscal_period=self.fiscal_period, kind="fact")


#: A fact's words for the text search: its label, its concept read as words, its segment's axis and member.
#: The same expression as the `facts_search` index (008_facts_search_index.sql), so the index serves it.
SEARCH = ("to_tsvector('english', f.label || ' ' || "
          "regexp_replace(split_part(f.concept, ':', 2), '([a-z0-9])([A-Z])', '\\1 \\2', 'g') || ' ' || "
          "regexp_replace(translate(f.dimensions, '=;', '  '), '([a-z0-9])([A-Z])', '\\1 \\2', 'g'))")

_SELECT = f"""
SELECT f.id, f.accession, f.concept, f.label, f.period_start, f.period_end, f.duration, f.unit, f.value, f.decimals,
       f.dimensions, f.in_table, x.ticker, x.form, x.fiscal_year, x.fiscal_period, x.period_end,
       ts_rank_cd({SEARCH}, q) AS rank
FROM facts f JOIN filings x USING (accession), to_tsquery('english', %s) AS q
WHERE f.accession = ANY(%s) AND {SEARCH} @@ q
ORDER BY rank DESC, f.id
LIMIT %s
"""


#: Words every kind of line item shares. A member made of them ("AccumulatedOtherComprehensiveIncomeMember")
#: is not named by a question that only asks for "net income".
GENERIC = {"net", "income", "total", "revenue", "revenues", "sales", "operating", "other", "expense", "expenses",
           "cash", "assets", "liabilities", "equity", "comprehensive", "accumulated", "loss", "losses", "gain",
           "gains", "interest", "tax", "taxes", "common", "stock", "member", "members"}


def segment_tokens(hit: FactHit) -> set[str]:
    """A segment's member as written and split: "IPhone" is "iphone", "GreaterChina" is "greater" and "china"."""
    return (tokens(hit.member_words) | tokens(hit.member_words, camel=True)) - GENERIC


def meets(word: str, others: set[str]) -> bool:
    """A word is among others, or one begins the other: "buy" meets "buybac", "sale" meets "sales"."""
    return word in others or any(o.startswith(word) or word.startswith(o) for o in others if len(o) >= 3)


def score(hit: FactHit, wanted: set[str], idf: dict[str, float], durations: set[str] | None) -> float:
    label, concept, segment = tokens(hit.label), tokens(concept_words(hit.concept)), segment_tokens(hit)
    seen = {w for w in wanted if meets(w, label | concept | segment)}
    if not seen:
        return 0.0
    value = sum(idf[w] * (1.2 if meets(w, segment) else 1.0 if meets(w, label) else 0.6) for w in seen) / sum(idf.values())
    own = label or concept
    value *= 0.5 + 0.5 * sum(meets(t, wanted) for t in own) / len(own)    # a label of the question's own words
    if hit.dimensions and not any(meets(w, segment) for w in wanted):
        value *= 0.5                                             # a segment's figure, and no segment named
    if durations and hit.duration is not None:
        value *= 1.25 if hit.duration in durations else 0.5
    if hit.filing_end is not None and abs((hit.end - hit.filing_end).days) <= 7:
        value *= 1.2                                             # the filing's own period, not a comparative
    if hit.in_table:
        value *= 1.05
    return value


def search(conn, accessions: list[str] | tuple[str, ...], question: str, durations: set[str] | None = None,
           k: int | None = None) -> list[FactHit]:
    """The `k` facts of these filings that best fit the question, best first."""
    k = config.FACT_K if k is None else k
    asked = words(question)
    if not accessions or not asked or k <= 0:
        return []
    hits = [FactHit(*row) for row in conn.execute(_SELECT, (" | ".join(asked), list(accessions),
                                                           config.FACT_CANDIDATES)).fetchall()]
    wanted = {w[:6] for w in asked}
    if not hits:
        return []
    df = dict.fromkeys(wanted, 0)
    for h in hits:
        words_of_hit = tokens(h.label) | tokens(concept_words(h.concept)) | segment_tokens(h)
        for w in wanted:
            if meets(w, words_of_hit):
                df[w] += 1
    idf = {w: math.log((len(hits) + 1) / (n + 1)) + 1 for w, n in df.items()}
    for h in hits:
        h.score = score(h, wanted, idf, durations)
    # A candidate with no word in common by these rules still matched the database's stemmer: it stays, last.
    return sorted(hits, key=lambda h: (-h.score, -h.rank, h.id))[:k]
