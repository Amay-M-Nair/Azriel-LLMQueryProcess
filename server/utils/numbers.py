"""Reading figures out of text, and deciding when two are the same figure (NEO R9).

One reader for every place that counts figures: the golden set's `check`, the
evaluation's figure recall (`evaluation.figures`) and the numeric verifier
(`backend.numeric_check`, ROADMAP 7.3).

- A **number** is digits, with thousands separators and decimals as printed:
  "478,834", "4.4", "0.78".
- A **figure** is a number that is not a year ("2026"), a day of the month
  ("September 26", "Dec 28") or part of a form's name ("10-K").
- Two figures are **the same** when they agree to the coarser of their roundings,
  allowing one to be written in another unit (391,035 million is 391.0 billion).
  A one-digit whole number is never rescaled: "5%" is not "$5,123 million".
  Signs are ignored here: "(210)" and "a decrease of 210" are one figure, and
  whether a figure rose or fell is the verifier's question, not this one.
"""

from __future__ import annotations

import re

NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?!\d)")
YEAR = re.compile(r"(19|20)\d\d")
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December"
           "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec")
#: The text before a day of the month ends with a month's name: "September 26", "Dec. 28".
DAY = re.compile(rf"\b(?:{_MONTHS})\.?\s+$")
FORM = re.compile(r"[-\u2010\u2011\u2012\u2013]\s?[KQ]\b")       # "10-K", "10\u2011K" (a non-breaking hyphen)
SCALES = (1.0, 1e-3, 1e3, 1e-6, 1e6)

Figure = tuple[float, int]          # (value, decimal places as written)


def numbers_in(text: str) -> list[tuple[float, int, str, int]]:
    """(value, decimal places, as written, position) for each number in `text`."""
    out = []
    for m in NUMBER.finditer(text):
        digits = m.group(1).replace(",", "")
        decimals = m.group(2) or ""
        out.append((float(f"{digits}.{decimals}" if decimals else digits), len(decimals), m.group(0), m.start()))
    return out


def is_figure(text: str, written: str, places: int, at: int) -> bool:
    """Whether the number `written` at `at` in `text` is a figure, not a year, a day or a form's name."""
    if not places and (YEAR.fullmatch(written) or DAY.search(text[:at])):
        return False
    return not FORM.match(text, at + len(written))


def figures_in(text: str) -> list[Figure]:
    """The figures `text` states, in order."""
    return [(value, places) for value, places, written, at in numbers_in(text) if is_figure(text, written, places, at)]


def same(a: Figure, b: Figure) -> bool:
    """`a` and `b` are one figure, rounded, or written in another unit (thousands, millions)."""
    (va, pa), (vb, pb) = (abs(a[0]), a[1]), (abs(b[0]), b[1])
    for scale in SCALES:
        if scale != 1.0 and ((vb < 10 and not pb) or (va < 10 and not pa)):
            continue
        tolerance = max(0.5 * 10 ** -pa, 0.5 * 10 ** -pb * scale) + 1e-9
        if abs(va - vb * scale) <= tolerance:
            return True
    return False
