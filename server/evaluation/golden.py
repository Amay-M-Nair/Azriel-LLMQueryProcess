"""The golden set (ROADMAP 1.4): hand-verified questions over the pinned snapshot.

    python -m evaluation.golden       # validate it against the filings

`golden.jsonl` is the owner's 101 questions, on the first six companies. `golden_added.jsonl` holds 48 on the nine added
on 2026-12-25 (NEO D16): drafted by an AI assistant from the filings, every quote located and every figure checked against
the filings' own tagged facts by script. No person has reviewed those yet, so they are kept apart, with no `verified` stamp.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from datetime import date
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evaluation import snapshot as snap
from ingestion.filings import load_filing_text
from utils import config, numbers

GOLDEN = config.PROJECT_ROOT / "evaluation" / "golden.jsonl"
ADDED = config.PROJECT_ROOT / "evaluation" / "golden_added.jsonl"

MIN_CASES, MAX_CASES = 60, 101   # 101: every reviewed draft was approved (2026-11-26)
MIN_PER_TYPE = 8
MIN_FROM_10Q = 20


class QuestionType(StrEnum):
    TABLE_LOOKUP = "table_lookup"      # a figure read off a financial table
    TEXT_LOOKUP = "text_lookup"        # a fact stated in prose
    FOLLOW_UP = "follow_up"            # only makes sense after `history`
    CROSS_PERIOD = "cross_period"      # year over year, quarter over quarter, or a derived Q4
    DEFINITION = "definition"          # what a term means in this filing
    SUMMARY = "summary"                # drawn from several passages
    UNANSWERABLE = "unanswerable"      # the snapshot does not say; the right answer is to decline


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Span(_Strict):
    """A passage that answers the question: filing_text[start_char:end_char] == quote."""

    accession: str = Field(pattern=r"^\d{10}-\d{2}-\d{6}$")
    start_char: int = Field(ge=0)
    end_char: int
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _length_matches(self):
        if self.end_char - self.start_char != len(self.quote):
            raise ValueError(f"span {self.start_char}:{self.end_char} is not {len(self.quote)} characters long")
        return self


class Period(_Strict):
    """A company and period the question is about. `fiscal_period` None means the whole year."""

    ticker: str
    fiscal_year: int
    fiscal_period: str | None = Field(default=None, pattern=r"^(FY|Q1|Q2|Q3|Q4)$")


class Turn(_Strict):
    question: str
    answer: str


class Verification(_Strict):
    by: str = Field(min_length=1)
    on: date
    note: str = ""


class GoldenCase(_Strict):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    type: QuestionType
    question: str = Field(min_length=5)
    history: list[Turn] = []
    answer: str = Field(min_length=1)          # the reference answer
    spans: list[Span] = []
    about: list[Period] = Field(min_length=1)  # what the question asks about
    calculation: str = ""                      # how a derived figure is worked out, if it is
    verified: Verification | None = None
    notes: str = ""

    @property
    def periods(self) -> set[tuple[str, int, str | None]]:
        return {(p.ticker, p.fiscal_year, p.fiscal_period) for p in self.about}

    @model_validator(mode="after")
    def _shape_fits_type(self):
        t = self.type
        if (t is QuestionType.UNANSWERABLE) != (not self.spans):
            raise ValueError("an unanswerable case has no spans, and every other case has at least one")
        if (t is QuestionType.FOLLOW_UP) != bool(self.history):
            raise ValueError("a follow-up has history, and no other type does")
        if t is QuestionType.CROSS_PERIOD and len(self.periods) < 2:
            raise ValueError("a cross-period case is about at least two periods")
        if t is QuestionType.SUMMARY and len(self.spans) < 2:
            raise ValueError("a summary draws on at least two spans")
        return self


# --- Files -----------------------------------------------------------------------------

def load(path: Path = GOLDEN) -> list[GoldenCase]:
    """Every case in a .jsonl file. Raises with the line number on the first bad one."""
    if not path.exists():
        return []
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(GoldenCase.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
    return cases


# --- Checking against the filings ----------------------------------------------------------

@lru_cache(maxsize=None)
def _pinned() -> dict[str, dict]:
    return {f["accession"]: f for f in snap.load()["filings"]}


@lru_cache(maxsize=16)
def filing_text(accession: str) -> str:
    pinned = _pinned()[accession]
    return load_filing_text(snap.paths({"filings": [pinned]})[0], pinned["sha256"])


def problems(cases: list[GoldenCase], text_of=filing_text, pinned: dict | None = None) -> list[str]:
    """Everything wrong with a set of cases that the schema alone cannot see."""
    pinned = _pinned() if pinned is None else pinned
    found = []
    ids = Counter(c.id for c in cases)
    found += [f"id {i!r} is used {n} times" for i, n in ids.items() if n > 1]
    for case in cases:
        for span in case.spans:
            if span.accession not in pinned:
                found.append(f"{case.id}: {span.accession} is not in the snapshot")
                continue
            text = text_of(span.accession)
            if text[span.start_char:span.end_char] != span.quote:
                found.append(f"{case.id}: the quote is not at {span.start_char}:{span.end_char} in {span.accession}")
        for period in case.about:
            if period.ticker not in {f["ticker"] for f in pinned.values()}:
                found.append(f"{case.id}: {period.ticker} is not a snapshot company")
        uncited = uncited_figures(case)
        if uncited:
            found.append(f"{case.id}: no cited passage or calculation gives {', '.join(uncited)}")
    return found


# A reference answer may say only what its cited passages say. A person checks the prose; every figure must appear in a
# cited quote or in the calculation, allowing for rounding and for millions written as billions.
_NUMBER_WORDS = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def uncited_figures(case: GoldenCase) -> list[str]:
    """Figures in the reference answer that no cited quote or the calculation gives."""
    if not case.spans:
        return []
    source = " ".join([s.quote for s in case.spans] + [case.calculation])
    values = [v for v, _, _, _ in numbers.numbers_in(source)]
    values += [_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", source.lower()) if w in _NUMBER_WORDS]
    missing = []
    for value, places, written, at in numbers.numbers_in(case.answer):
        if not places and (numbers.YEAR.fullmatch(written) or numbers.DAY.search(case.answer[:at])):
            continue  # a year or a day of the month, not a figure
        tolerance = 0.5 * 10 ** -places + 1e-9
        if not any(abs(v * scale - value) <= tolerance for v in values for scale in (1, 1e-3, 1e3)):
            missing.append(written)
    return missing


def coverage(cases: list[GoldenCase], pinned: dict | None = None) -> dict:
    """The counts the 1.4 "done when" is stated in."""
    pinned = _pinned() if pinned is None else pinned
    forms = {a: f["form"] for a, f in pinned.items()}
    from_10q = sum(1 for c in cases if any(forms.get(s.accession) == "10-Q" for s in c.spans))
    return {
        "cases": len(cases),
        "by_type": {t.value: sum(1 for c in cases if c.type is t) for t in QuestionType},
        "from_10q": from_10q,
        "verified": sum(1 for c in cases if c.verified is not None),
    }


def shortfalls(cases: list[GoldenCase], pinned: dict | None = None) -> list[str]:
    """What stands between these cases and a finished golden set."""
    cov = coverage(cases, pinned)
    out = []
    if not MIN_CASES <= cov["cases"] <= MAX_CASES:
        out.append(f"{cov['cases']} cases; the set needs {MIN_CASES}-{MAX_CASES}")
    out += [f"{n} {t} case(s); each type needs {MIN_PER_TYPE}" for t, n in cov["by_type"].items() if n < MIN_PER_TYPE]
    if cov["from_10q"] < MIN_FROM_10Q:
        out.append(f"{cov['from_10q']} cases answered from 10-Qs; the set needs {MIN_FROM_10Q}")
    if cov["verified"] < cov["cases"]:
        out.append(f"{cov['cases'] - cov['verified']} case(s) not verified by hand")
    return out


def main() -> int:
    cases = load(GOLDEN)
    bad, cov = problems(cases), coverage(cases)
    print(f"{GOLDEN.name}: {cov['cases']} cases, {cov['from_10q']} from 10-Qs, {cov['verified']} verified")
    print("  " + ", ".join(f"{t} {n}" for t, n in cov["by_type"].items()))
    for line in [f"PROBLEM {p}" for p in bad] + shortfalls(cases):
        print(f"  {line}")
    added = load(ADDED)
    bad_added, cov = problems(cases + added), coverage(added)
    print(f"{ADDED.name}: {cov['cases']} cases, {cov['from_10q']} from 10-Qs, {cov['verified']} verified")
    for line in bad_added:
        print(f"  PROBLEM {line}")
    return int(bool(bad or bad_added))


if __name__ == "__main__":
    sys.exit(main())
