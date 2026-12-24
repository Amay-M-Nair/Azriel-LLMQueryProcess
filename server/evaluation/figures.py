"""Does the answer state the reference's figures? (NEO, R5)

Figures are read and compared by `utils.numbers`: rounding to the coarser and another unit are allowed, signs ignored.

- `figure_recall`: the share of the reference's figures the answer states.
- `multi_hop_pass`: for a cross-period case, 1 when it states the headline figure, the result of the first step of the
  case's calculation.
"""

from __future__ import annotations

import re

from evaluation import golden
from utils import numbers

MULTI_HOP_TYPE = "cross_period"

_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")

Figure = numbers.Figure
figures_in = numbers.figures_in
_same = numbers.same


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
