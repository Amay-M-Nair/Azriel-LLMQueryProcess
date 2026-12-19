"""Does the answer state the reference's figures? (NEO, R5; P4)

- The reference's figures are the numbers in the golden answer, less years,
  days of the month and form names (10-K, 10-Q), the same rule `golden check`
  uses for a reference's own figures.
- A reference figure is found when the answer states it, allowing for
  rounding to the coarser of the two and for a different unit (391,035 million
  written as 391.0 billion, or 4.0 trillion). Signs are ignored: "(210)" and
  "a decrease of 210" are the same figure.
- The answer's figures are read from its claims, without citation markers. A
  declined answer states no figures.

- `figure_recall`: per answerable case with figures, the share found.
- `multi_hop_pass`: per cross-period case (the golden set's multi-hop type,
  ROADMAP 6.1's "the multi-hop questions pass"), 1 when the answer states the
  reference's headline figure, else 0. The headline is what the question
  asks for: the result of the first step of the case's calculation ("Q4 =
  full year - nine months = 478,834 - 364,357 = 114,477" gives 114,477), every cross-period case having one, or else the
  reference's first figure. The figures it came from are what `figure_recall`
  counts. This is the measure R5 gives 6.1's *done when*.
"""

from __future__ import annotations

import re

from evaluation import golden
from utils import numbers

MULTI_HOP_TYPE = "cross_period"

_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")

# The matcher is shared (NEO R9): `utils.numbers`. The names stay for the callers and tests that use them.
Figure = numbers.Figure
figures_in = numbers.figures_in
_same = numbers.same
_FORM = numbers.FORM
_SCALES = numbers.SCALES


def answer_text(record: dict) -> str:
    """What the answer states: its claims, or its text without citation markers; nothing if declined."""
    if record.get("declined"):
        return ""
    answer = record.get("answer")
    if answer:
        return " ".join(c["text"] for c in answer.get("claims", []))
    return _CITATION.sub("", record.get("response") or "")


def headline(case: golden.GoldenCase) -> Figure | None:
    """What the question asks for: the result of the calculation's first step, or the reference's first figure."""
    step = case.calculation.split(";")[0]            # "Q4 = full year - nine months = 478,834 - 364,357 = 114,477"
    if "=" in step:
        found = figures_in(step.rsplit("=", 1)[1])
        if found:
            return found[0]
    reference = figures_in(case.answer)
    return reference[0] if reference else None


def check(case: golden.GoldenCase, record: dict) -> dict | None:
    """{"reference", "found", "headline", "missing"} for one case, or None when its reference states no figure."""
    reference = figures_in(case.answer)
    if not reference:
        return None
    stated = figures_in(answer_text(record))
    missing = [f for f in reference if not any(_same(s, f) for s in stated)]
    return {"reference": len(reference), "found": len(reference) - len(missing),
            "headline": any(_same(s, headline(case)) for s in stated), "missing": [f"{v:g}" for v, _ in missing]}


def scores(case: golden.GoldenCase, record: dict) -> dict[str, float | None]:
    """The per-case numbers: `figure_recall`, and `multi_hop_pass` on a cross-period case."""
    result = check(case, record)
    out: dict[str, float | None] = {"figure_recall": None if result is None
                                    else result["found"] / result["reference"]}
    if case.type.value == MULTI_HOP_TYPE:
        out["multi_hop_pass"] = None if result is None else float(result["headline"])
    return out
