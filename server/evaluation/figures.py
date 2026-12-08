"""Does the answer state the reference's figures? (NEO, R5; P4)

A free, exact check beside the judge's answer correctness. For a financial
question the figure is the answer: "$391.0 billion" is right and "$383.3
billion" is wrong however fluent the sentence around it.

- The reference's figures are the numbers in the golden answer, less years,
  days of the month and form names (10-K, 10-Q), the same rule `golden check`
  uses for a reference's own figures.
- A reference figure is found when the answer states it, allowing for
  rounding to the coarser of the two and for a different unit (391,035 million
  written as 391.0 billion, or 4.0 trillion). Signs are ignored: "(210)" and
  "a decrease of 210" are the same figure.
- The answer's figures are read from its claims, without citation markers. A
  declined answer states no figures.

Two numbers come out of it (`evaluate.build_result`):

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

MULTI_HOP_TYPE = "cross_period"

_FORM = re.compile(r"-[KQ]\b")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_SCALES = (1.0, 1e-3, 1e3, 1e-6, 1e6)

Figure = tuple[float, int]          # (value, decimal places as written)


def figures_in(text: str) -> list[Figure]:
    """The figures `text` states: numbers that are not a year, a day of the month or a form name."""
    out = []
    for value, places, written, at in golden._numbers(text):
        if not places and (golden._YEAR.fullmatch(written) or golden._DAY.search(text[:at])):
            continue
        if _FORM.match(text, at + len(written)):
            continue
        out.append((value, places))
    return out


def _same(a: Figure, b: Figure) -> bool:
    """`a` and `b` are one figure, rounded or written in another unit.

    The tolerance is the coarser of the two roundings, in the units compared.
    A one-digit whole number is never rescaled: "5%" is not "$5,123 million".
    """
    (va, pa), (vb, pb) = (abs(a[0]), a[1]), (abs(b[0]), b[1])
    for scale in _SCALES:
        if scale != 1.0 and ((vb < 10 and not pb) or (va < 10 and not pa)):
            continue
        tolerance = max(0.5 * 10 ** -pa, 0.5 * 10 ** -pb * scale) + 1e-9
        if abs(va - vb * scale) <= tolerance:
            return True
    return False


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
