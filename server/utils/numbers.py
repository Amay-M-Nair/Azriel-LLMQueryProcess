"""Reading figures out of text, and deciding when two are the same figure.

One matcher for what used to be three (NEO R9): the golden set's `check`, the
evaluation's figure recall (`evaluation.figures`), and 7.3's numeric verifier
(`backend.numeric_check`) all count a figure the same way.

- A **figure** is a number that is not a year, a day of the month or a form name
  (10-K, 10-Q), as `(value, decimal places as written)`.
- Two figures are **the same** when they agree to the coarser of their roundings,
  allowing a different unit (391,035 million written as 391.0 billion). A
  one-digit whole number is never rescaled: "5%" is not "$5,123 million". Signs
  are ignored: "(210)" and "a decrease of 210" are one figure.
"""

from __future__ import annotations

import re

NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?!\d)")
YEAR = re.compile(r"(19|20)\d\d")
DAY = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December"
                 r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?\s+$")
FORM = re.compile(r"-[KQ]\b")
SCALES = (1.0, 1e-3, 1e3, 1e-6, 1e6)

Figure = tuple[float, int]          # (value, decimal places as written)


def numbers_in(text: str) -> list[tuple[float, int, str, int]]:
    """(value, decimal places, as written, position) for each number in `text`."""
    return [(float(m.group(1).replace(",", "") + (f".{m.group(2)}" if m.group(2) else "")),
             len(m.group(2) or ""), m.group(0), m.start()) for m in NUMBER.finditer(text)]


def is_figure(text: str, written: str, places: int, at: int) -> bool:
    """Whether the number written at `at` in `text` is a figure: not a year, a day of the month or a form name."""
    if not places and (YEAR.fullmatch(written) or DAY.search(text[:at])):
        return False
    return not FORM.match(text, at + len(written))


def figures_in(text: str) -> list[Figure]:
    """The figures `text` states."""
    return [(value, places) for value, places, written, at in numbers_in(text) if is_figure(text, written, places, at)]


def same(a: Figure, b: Figure) -> bool:
    """`a` and `b` are one figure, rounded or written in another unit.

    The tolerance is the coarser of the two roundings, in the units compared.
    """
    (va, pa), (vb, pb) = (abs(a[0]), a[1]), (abs(b[0]), b[1])
    for scale in SCALES:
        if scale != 1.0 and ((vb < 10 and not pb) or (va < 10 and not pa)):
            continue
        tolerance = max(0.5 * 10 ** -pa, 0.5 * 10 ** -pb * scale) + 1e-9
        if abs(va - vb * scale) <= tolerance:
            return True
    return False
