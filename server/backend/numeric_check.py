"""Does every figure in a claim appear in the excerpts it cites? (ROADMAP 7.3)

A deterministic check, no model call. For each figure a claim states, it looks
in the excerpts the claim cites for the same figure, reading each as the filing
printed it:

- **Units and scale.** "$478.8 billion", "478,834 million" and a table cell
  "478,834" under "(in millions)" are one figure. A percentage, a share count and
  a dollar amount are not: "$200,000" is not a cell of "200,000" under
  "Aggregate number of shares to be sold" (NEO R4 case 1).
- **Signs.** "(210)" and "a decrease of 210" are one figure (`utils.numbers`).
- **The column.** A 10-Q table lists three-month and nine-month columns side by
  side. A claim about the three months whose figure sits only in a nine-month
  column is not supported. The column is read from the table's header rows
  (`db.tables`, 4.2's stored tables) when the chunk lies in one.
- **Worked results.** A figure the calculator worked out (6.1), or a difference
  or percentage change between two cells of one row, is supported: it is
  arithmetic on figures the filing prints.

Where the figure is nowhere in the cited excerpts the verdict says whether it is
in another retrieved excerpt (a wrong citation) or in none (not found).

What it does not check: that the row is the measure the claim names (net sales
against total revenues), or that a column's *year* is the claim's year. The
header rows say too little to do either without a false alarm on a company whose
fiscal year is not the calendar year. The 7.2 checker reads those.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from db.tables import StoredTable
from schemas import Answer
from utils import config, numbers

# --- The status of one figure ---------------------------------------------------------------

FOUND = "found"                  # in a cited excerpt, in a compatible unit and column
CALCULATOR = "calculator"        # a result (or input) of the calculator's lines (6.1)
DERIVED = "derived"              # a difference or change between two cells of one row
WRONG_UNIT = "wrong_unit"        # only in a cell of another kind: shares, a percentage, dollars
WRONG_COLUMN = "wrong_column"    # only in a column of another duration: nine months for three
WRONG_ROW = "wrong_row"          # only in rows whose label shares no word with the claim
WRONG_COMPANY = "wrong_company"  # only in the filings of a company the claim does not name
UNCITED = "uncited"              # not in the cited excerpts, but in another retrieved one
NOT_FOUND = "not_found"          # in none of the excerpts
CALCULATOR_INPUTS = "calculator_inputs"   # a calculator result, whose inputs the cited excerpts do not hold
SUPPORTED = (FOUND, CALCULATOR, DERIVED)

THOUSAND, MILLION, BILLION, TRILLION = 1e3, 1e6, 1e9, 1e12
SCALE_WORDS = {"thousand": THOUSAND, "million": MILLION, "billion": BILLION, "trillion": TRILLION}
#: What a number counts, when it counts things: not dollars, and not a percentage.
COUNT_WORDS = ("shares", "share", "employees", "employee", "people", "associates", "units", "unit", "clubs", "stores",
               "patients", "customers", "barrels", "locations", "countries", "members", "subscribers", "accounts")
_DURATIONS = {"three months": "3M", "six months": "6M", "nine months": "9M", "fiscal year ended": "FY"}

_AFTER_UNITS = re.compile(r"^\s*(?:(thousand|million|billion|trillion)s?\b)?", re.IGNORECASE)
_PERCENT_AFTER = re.compile(r"^\s*(?:%|percent\b|per cent\b|percentage\b)", re.IGNORECASE)
_DOLLARS_AFTER = re.compile(r"^\s*(?:dollars|USD)\b", re.IGNORECASE)
_PERIOD_WORDS = re.compile(r"^\s*[-\u2010\u2011\u2012\u2013\u2014]?\s*(?:weeks?|months?|years?|days?|quarters?|segments?)\b",
                           re.IGNORECASE)
_PERIOD_RANGE = re.compile(r"^\s*[-\u2010-\u2014]?\s*(?:or|to|and)\s+\d+\s*[-\u2010-\u2014]?\s*(?:weeks?|months?|years?|days?)\b",
                           re.IGNORECASE)                       # the 52 in "52- or 53-week"
_SENTENCE_END = re.compile(r"(?<=[a-z0-9)])\. (?=[A-Z])")          # not after "U.S." or a capital initial
_PER_SHARE = re.compile(r"per\s+(?:diluted\s+|basic\s+)?share", re.IGNORECASE)
_COUNT = re.compile(r"\b(?:" + "|".join(COUNT_WORDS) + r")\b", re.IGNORECASE)
_UNSCALED_ROW = re.compile(r"per\s+(?:diluted\s+|basic\s+)?share|\bratio\b", re.IGNORECASE)
_TABLE_SCALE = re.compile(r"in\s+(thousands|millions|billions)", re.IGNORECASE)
_PERCENT_COLUMN = re.compile(r"%|percent|change|growth|margin", re.IGNORECASE)
_QUARTER_TOKEN = re.compile(r"\b[1-4]Q\d\d\b")


# --- A figure a claim states ------------------------------------------------------------------

@dataclass(frozen=True)
class ClaimFigure:
    """One figure as a claim states it."""

    written: str                 # "$478.8 billion", "4.4%", "200,000"
    value: float
    places: int
    scale: float                 # 1 when no scale word follows
    unit: str | None             # "usd" ($ or "dollars"), "percent", "count" (shares, employees...), or None
    checked: bool = True         # False for a small whole number with no unit ("3 segments")
    at: int = 0                  # where the number starts in the text

    @property
    def base(self) -> float:
        return abs(self.value) * self.scale

    @property
    def tolerance(self) -> float:
        return 0.5 * 10 ** -self.places * self.scale


def parse_figures(text: str) -> list[ClaimFigure]:
    """The figures `text` states, each with its unit and scale as written beside it."""
    out = []
    for value, places, written, at in numbers.numbers_in(text):
        if not numbers.is_figure(text, written, places, at):
            continue
        end = at + len(written)
        after = text[end:end + 60]
        if _PERIOD_WORDS.match(after) or _PERIOD_RANGE.match(after):      # "53 weeks", "52- or 53-week"
            continue
        units = _AFTER_UNITS.match(after)
        scale_word = units.group(1)
        scale = SCALE_WORDS[scale_word.lower()] if scale_word else 1.0
        beyond = after[units.end():]
        before = text[max(0, at - 3):at]
        if _PERCENT_AFTER.match(after):
            unit = "percent"
        elif before.endswith("$") or _DOLLARS_AFTER.match(beyond):
            unit = "usd"
        elif _COUNT.search(beyond[:30]) and not _PER_SHARE.match(beyond.strip()):
            unit = "count"
        else:
            unit = None
        tiny = not places and value < 10 and unit is None and scale == 1.0
        percent = _PERCENT_AFTER.match(after)
        shown = text[at - (1 if before.endswith("$") else 0):end + (percent.end() if percent else
                                                                        units.end() if scale_word else 0)]
        out.append(ClaimFigure(shown.strip(), value, places, scale, unit, checked=not tiny, at=at))
    return out


def claim_duration(text: str) -> str | None:
    """The period a claim is about, as 3M, 6M, 9M, FY or Q4, or None when it names none or several."""
    t = text.lower().replace("-", " ")
    found = set()
    if re.search(r"three and (?:six|nine) months", t):
        found.update(("3M", "9M" if "nine" in t else "6M"))
    if re.search(r"nine months|first nine|year to date|\bytd\b", t):
        found.add("9M")
    if re.search(r"six months|first half|first six", t):
        found.add("6M")
    if re.search(r"three months|third quarter|second quarter|first quarter|quarter ended|\bq[123]\b", t):
        found.add("3M")
    if re.search(r"fourth quarter|\bq4\b", t):
        found.add("Q4")
    if not found and re.search(r"fiscal year|full year|year ended|\bfiscal 20\d\d\b|\bfy\b|\bfor 20\d\d\b", t):
        found.add("FY")
    return found.pop() if len(found) == 1 else None


# --- Where a figure is printed ---------------------------------------------------------------------

@dataclass(frozen=True)
class Place:
    """One figure printed in an excerpt, with what the filing says around it."""

    excerpt: int
    value: float
    places: int
    scale: float | None          # what the cell is a multiple of: 1e6 under "(in millions)"; None if unknown
    unit: str | None
    duration: str | None         # the column's period: 3M, 6M, 9M, FY; None if the header does not say
    label: str                   # the row's label, or the sentence the figure is in
    column: str = ""             # the column's header text, for a table cell
    cell: str = ""
    inputs: tuple[tuple[float, int], ...] = ()      # for a calculator result: the figures it was worked from

    @property
    def base(self) -> float | None:
        return None if self.scale is None else abs(self.value) * self.scale


def table_scale(table: StoredTable) -> float | None:
    """The multiple the table's figures are in, from its caption and header rows ("(in millions)")."""
    text = " ".join([table.caption, *(c for row in table.header[:3] for c in row)])
    found = _TABLE_SCALE.search(text)
    return {"thousands": THOUSAND, "millions": MILLION, "billions": BILLION}[found.group(1).lower()] if found else None


def column_header(table: StoredTable, j: int, cells: int) -> list[str]:
    """The header text above value column `j` of a row with `cells` cells.

    A header row lines up with the cells when it has as many entries (or one more,
    for the label column); a row with fewer entries spans equal groups of columns.
    Rows that fit neither way say nothing about this column.
    """
    labels = []
    for row in table.header[:4]:
        if len(row) == cells + 1:
            labels.append(row[j + 1])
        elif len(row) == cells:
            labels.append(row[j])
        elif len(row) > 2 and cells % (len(row) - 1) == 0:       # a label cell, then groups of equal width
            labels.append(row[1 + j // (cells // (len(row) - 1))])
        elif 1 < len(row) <= cells and cells % len(row) == 0:
            labels.append(row[j // (cells // len(row))])
    return labels


def label_duration(label: str) -> str | None:
    """The period one header label names, or None when it names none or several."""
    t = label.lower()
    found = set()
    for words, key in (("nine months", "9M"), ("six months", "6M"), ("three months", "3M")):
        if words in t:
            found.add(key)
    if _QUARTER_TOKEN.search(label):
        found.add("3M")
    if re.search(r"year ended|years ended|fiscal year|twelve months|52 weeks|53 weeks", t):
        found.add("FY")
    return found.pop() if len(found) == 1 else None


def column_duration(labels: list[str], form: str) -> str | None:
    """The period of a column from its header labels, the most specific (lowest) row first.

    "3Q25" under a group that says "Nine months ended" is the quarter; "2025" under it is the nine months.
    """
    for label in reversed(labels):
        if (found := label_duration(label)):
            return found
    if form == "10-K" and re.search(r"\b(?:19|20)\d\d\b", " ".join(labels)):
        return "FY"                                       # a 10-K's year columns are full years
    return None


def cell_unit(cell: str, column: str, label: str) -> str | None:
    """What a table cell counts: its own "$" or "%", else its column's header, else its row's label."""
    if "%" in cell:
        return "percent"
    if "$" in cell:
        return "usd"
    if _PERCENT_COLUMN.search(column):                       # "Percentage Change", "% Change", "Margin"
        return "percent"
    if _PER_SHARE.search(column) or _PER_SHARE.search(label):
        return "usd"
    if _COUNT.search(column) or _COUNT.search(label):
        return "count"
    return None


@dataclass
class Excerpt:
    """An excerpt as the verifier reads it: its text, and the figures printed in it."""

    n: int
    text: str
    form: str = ""
    start_char: int = -1
    end_char: int = -1
    tables: list[StoredTable] = field(default_factory=list)
    ticker: str = ""                                      # the company whose filing it is from, when known
    places: list[Place] = field(init=False)
    rows: list[list[Place]] = field(init=False)           # the structured places, row by row

    def __post_init__(self) -> None:
        self.places, self.rows = [], []
        covered = False
        for table in self.tables:
            scale = table_scale(table)
            for row in table.rows:
                if not self._inside(row.start_char, row.end_char):
                    continue
                covered = True
                got = []
                for j, (cell, value) in enumerate(zip(row.cells, row.values)):
                    if value is None:
                        continue
                    labels = column_header(table, j, len(row.cells))
                    column = " / ".join(x for x in labels if x)
                    heading = " / ".join(x for x in labels if x and len(x) <= 80)      # not a data row in disguise
                    decimals = len(re.search(r"\.(\d+)", cell).group(1)) if re.search(r"\.(\d+)", cell) else 0
                    unit = cell_unit(cell, heading, row.label)
                    unscaled = unit == "percent" or bool(_UNSCALED_ROW.search(row.label))
                    got.append(Place(self.n, value, decimals, 1.0 if unscaled else scale, unit,
                                     column_duration(labels, self.form), row.label, column, cell))
                if got:
                    self.rows.append(got)
                    self.places += got
        self.places += prose_places(self.n, self.text, skip_table_lines=covered)

    def _inside(self, start: int, end: int) -> bool:
        """A stored row counts when at least half of it lies inside this excerpt's text."""
        if self.start_char < 0 or start < 0 or end <= start:
            return False
        overlap = min(end, self.end_char) - max(start, self.start_char)
        return overlap * 2 >= end - start


_WORD_NUMBERS = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())} | {w: 10.0 * i for i, w in enumerate(
        "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_WORD_PERCENT = re.compile(r"\b((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ]\w+)?|[a-z]+)\s+percent\b",
                           re.IGNORECASE)
_TWO_DURATIONS = re.compile(r"three and (?:six|nine) months|three, six and nine months", re.IGNORECASE)


def word_percent(window: str) -> list[float]:
    """Percentages written in words ("eight percent higher", "twenty-one percent")."""
    out = []
    for m in _WORD_PERCENT.finditer(window):
        parts = re.split(r"[- ]", m.group(1).lower())
        if all(p in _WORD_NUMBERS for p in parts) and len(parts) <= 2:
            out.append(sum(_WORD_NUMBERS[p] for p in parts))
    return out


def prose_places(n: int, text: str, skip_table_lines: bool) -> list[Place]:
    """The figures printed in an excerpt's own words: each with the sentence around it.

    A line of cells joined by " | " is a table row, which the stored table (when the excerpt lies in
    one) already gave; without a stored table its figures are read here, with nothing known of the
    column.
    """
    out = []
    for line in text.split("\n"):
        if skip_table_lines and " | " in line:
            continue
        for fig in parse_figures(line):
            at = fig.at
            ends = [m.end() for m in _SENTENCE_END.finditer(line, 0, at)]          # where sentences begin, before the figure
            lo = max(ends[-2] if len(ends) > 1 else 0, at - 300, 0)                # this sentence and the one before it
            after = _SENTENCE_END.search(line, at)
            window = line[lo:(after.start() if after else len(line))][:400]
            if text.startswith("XBRL fact"):
                window = text[:400]                                                # a fact is one sentence of labels
            duration = None
            lowered = window.lower()
            for words, key in _DURATIONS.items():
                if words in lowered:
                    duration = key if duration is None else "?"
            if _TWO_DURATIONS.search(window):          # "for the three and nine months ended": both, so neither
                duration = "?"
            # A line of cells has no scale of its own (the header said it); a sentence writes its own.
            scale = None if " | " in line else (1.0 if fig.unit == "percent" else fig.scale)
            out.append(Place(n, fig.value, fig.places, scale, fig.unit,
                             None if duration == "?" else duration, window.strip()))
        for value in word_percent(line):
            out.append(Place(n, value, 0, 1.0, "percent", None, line.strip()[:400]))
    return out


# --- Matching -----------------------------------------------------------------------------------------

def agrees(fig: ClaimFigure, place: Place) -> bool:
    """The claim's figure and the printed one are one figure, to the coarser rounding, in the unit they share."""
    if fig.unit == "percent":
        # A percentage is what it says, whatever the table is "in", and only another percentage is it.
        return place.unit == "percent" and abs(fig.value - abs(place.value)) <= max(fig.tolerance, 0.5 * 10 ** -place.places) + 1e-9
    if place.base is not None and (fig.scale != 1.0 or fig.unit == "usd" or place.scale == 1.0):
        # Both known in plain units (a "$478.8 billion" claim against a cell of 478,834 under "in millions"):
        # compare them as they are.
        tolerance = max(fig.tolerance, 0.5 * 10 ** -place.places * (place.scale or 1.0)) + 1e-9
        return abs(fig.base - place.base) <= tolerance
    # The cell's scale is unknown: compare as `utils.numbers` does, allowing a different unit.
    return numbers.same((fig.value, fig.places), (place.value, place.places))


def unit_ok(fig: ClaimFigure, place: Place) -> bool:
    """The printed figure is not of another kind than the claim says: dollars, a percentage, or a count."""
    if fig.unit is None:
        return True
    return place.unit is None or fig.unit == place.unit


def duration_ok(duration: str | None, place: Place) -> bool:
    """The printed figure is not from a column of another period than the claim's."""
    return duration in (None, "Q4") or place.duration is None or duration == place.duration


# --- The check ------------------------------------------------------------------------------------------

@dataclass
class FigureCheck:
    figure: ClaimFigure
    status: str
    evidence: Place | None = None
    note: str = ""

    @property
    def supported(self) -> bool:
        return self.status in SUPPORTED


@dataclass
class ClaimNumbers:
    """The figures of one claim, each checked."""

    claim: int
    text: str
    figures: list[FigureCheck]

    @property
    def verdict(self) -> str:
        """no_figures (nothing to check here), supported, or unsupported."""
        if not self.figures:
            return "no_figures"
        return "supported" if all(f.supported for f in self.figures) else "unsupported"

    @property
    def problems(self) -> list[FigureCheck]:
        return [f for f in self.figures if not f.supported]


def worked_places(worked: list[str] | tuple[str, ...]) -> list[Place]:
    """The calculator's results ("Q4 ... = 478,834 - 364,357 = 114,477 million USD"), each with the figures it was worked from.

    Only the result counts as worked out; its inputs have to be in the cited excerpts (`check_figure`).
    """
    out = []
    for line in worked:
        parts = line.split(" = ")
        if len(parts) < 3:
            continue
        label, expression, result = parts[0], parts[-2], parts[-1]
        found = numbers.numbers_in(result)
        if not found:
            continue
        value, places, _written, _at = found[0]
        scale_word = re.search(r"(thousand|million|billion|trillion)", result, re.IGNORECASE)
        unit = "percent" if "%" in result or "percent" in result.lower() else "usd" if "USD" in result else None
        scale = 1.0 if unit == "percent" else SCALE_WORDS[scale_word.group(1).lower()] if scale_word else None
        out.append(Place(0, value, places, scale, unit, None, label, inputs=tuple(numbers.figures_in(expression))))
    return out


_STOP = {"total", "and", "the", "for", "per", "from", "net", "with", "its", "than"}


def _stem(word: str) -> str:
    """The first six letters: "repurchased" and "Repurchase", "increases" and "increased" meet."""
    return word[:6]


def words_of(text: str) -> set[str]:
    """The content words of a label or claim, lower case, "revenues" as "revenue", without footnote marks like "(a)"."""
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", re.sub(r"\([a-z0-9]\)", " ", text.lower())) if w not in _STOP}


def initialism_of(label: str, claim: str) -> bool:
    """The label is an acronym ("LCR", "HQLA") of words the claim spells out: "liquidity coverage ratio"."""
    for acronym in re.findall(r"\b[A-Z]{3,}\b", re.sub(r"\([a-z0-9]\)", " ", label)):
        initials = [w[0] for w in re.findall(r"[A-Za-z]+", claim.lower())]
        letters = acronym.lower()
        if any("".join(initials[i:i + len(letters)]) == letters for i in range(len(initials))):
            return True
    return False


def companies_in(text: str) -> set[str]:
    """The tickers of the tracked companies a text names ("Apple" is AAPL, "J&J" is JNJ)."""
    lowered = text.lower()
    return {ticker for ticker, names in config.COMPANY_NAMES.items()
            if any(re.search(rf"(?<![\w]){re.escape(name.lower())}(?![\w])", lowered) for name in names)}


def row_named(claim: str, place: Place) -> bool:
    """The row a figure is printed in is one the claim names: they share a content word, the label is an
    acronym of words the claim spells out, or the label has no content word ("U.S.")."""
    label = words_of(place.label)
    return not label or bool(label & words_of(claim)) or initialism_of(place.label, claim)


def names_row(claim: str, label: str) -> bool:
    """The claim says what the row is: at least 60% of the row label's content words are in the claim."""
    label_words = words_of(label)
    return bool(label_words) and len(label_words & words_of(claim)) / len(label_words) >= 0.6


def derived_places(rows: list[list[Place]], claim: str) -> list[Place]:
    """What two neighbouring cells of a row the claim names make: their difference, and the change in percent.

    Only for a row whose label the claim names, and only between neighbours of the same kind (a change
    column in between is skipped): any wider and an invented figure would find a pair to equal.
    """
    out = []
    for row in rows:
        if not row or not names_row(claim, row[0].label):
            continue
        like = [c for c in row if c.unit != "percent"]
        for a, b in zip(like, like[1:]):
            if a.unit != b.unit or a.scale != b.scale or not a.value or not b.value:
                continue
            out.append(Place(a.excerpt, abs(abs(a.value) - abs(b.value)), max(a.places, b.places), a.scale, a.unit,
                             None, a.label))
            for old in (a, b):
                out.append(Place(a.excerpt, abs(abs(a.value) - abs(b.value)) / abs(old.value) * 100, 6, 1.0,
                                 "percent", None, a.label))
    return out


def check_figure(fig: ClaimFigure, claim: str, duration: str | None, cited: list[Excerpt], others: list[Excerpt],
                 worked: list[Place]) -> FigureCheck:
    """One figure of a claim, looked for in the excerpts the claim cites."""
    cited_places = [p for e in cited for p in e.places]
    matches = [p for p in cited_places if agrees(fig, p)]
    right = [p for p in matches if unit_ok(fig, p) and duration_ok(duration, p)]
    tickers = {e.n: e.ticker for e in cited}
    named_companies = companies_in(claim)
    if named_companies and right:
        of_theirs = [p for p in right if not tickers.get(p.excerpt) or tickers[p.excerpt] in named_companies]
        if not of_theirs:
            other = tickers[right[0].excerpt]
            return FigureCheck(fig, WRONG_COMPANY, right[0],
                               f"printed only in {other}'s filing, and the claim names {', '.join(sorted(named_companies))}")
        right = of_theirs
    named = [p for p in right if row_named(claim, p)]
    if named:
        return FigureCheck(fig, FOUND, max(named, key=lambda p: names_row(claim, p.label)))
    unheld = None
    for w in worked:
        if agrees(fig, w) and unit_ok(fig, w):
            lacking = [i for i in w.inputs if not any(numbers.same(i, (p.value, p.places)) for p in cited_places)]
            if not lacking:
                return FigureCheck(fig, CALCULATOR, w, "the calculator's result, from figures in the cited excerpts")
            unheld = FigureCheck(fig, CALCULATOR_INPUTS, w,
                                 f"the calculator worked it from {', '.join(f'{v:,.{p}f}' for v, p in lacking)}, "
                                 "which the cited excerpts do not hold")
    derived = [p for p in derived_places([r for e in cited for r in e.rows], claim) if agrees(fig, p) and unit_ok(fig, p)]
    if derived:
        return FigureCheck(fig, DERIVED, derived[0], "worked out from two cells of one row")
    if right:
        return FigureCheck(fig, WRONG_ROW, right[0],
                           f"printed under \"{(right[0].label or right[0].column)[:70]}\", which the claim does not name")
    if matches:
        if any(unit_ok(fig, p) for p in matches):
            m = next(p for p in matches if unit_ok(fig, p))
            return FigureCheck(fig, WRONG_COLUMN, m, f"the claim is about {duration}; that column is {m.duration}")
        m = matches[0]
        return FigureCheck(fig, WRONG_UNIT, m, f"the claim states {fig.unit or 'a figure'}; the filing prints "
                                               f"{m.unit} there ({(m.column or m.label)[:60]})")
    if unheld:
        return unheld
    elsewhere = [p for e in others for p in e.places if agrees(fig, p) and unit_ok(fig, p)]
    if elsewhere:
        return FigureCheck(fig, UNCITED, elsewhere[0], f"printed in excerpt {elsewhere[0].excerpt}, which the claim does not cite")
    return FigureCheck(fig, NOT_FOUND)


def from_own_figures(fig: ClaimFigure, others: list[ClaimFigure]) -> bool:
    """`fig` is the difference of two other figures the claim states, or the change from one to the other in percent.

    "grew $3.5 billion, from $50.3 billion to $53.8 billion": the first is arithmetic on the others, each of
    which has been checked on its own.
    """
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            if a.unit == "percent" or b.unit == "percent" or a.unit != b.unit:
                continue
            gap = abs(a.base - b.base)
            if fig.unit != "percent" and abs(fig.base - gap) <= max(fig.tolerance, a.tolerance, b.tolerance) + 1e-9:
                return True
            if fig.unit == "percent":
                for old in (a, b):
                    if old.base and abs(fig.value - gap / old.base * 100) <= max(fig.tolerance, 0.05):
                        return True
    return False


def check_answer(answer: Answer, excerpts: list[Excerpt], worked: list[str] | tuple[str, ...] = ()) -> list[ClaimNumbers]:
    """Every claim of `answer`, its figures checked against the excerpts it cites.

    `excerpts` is numbered from 1 as the answer's citations are.
    """
    calculated = worked_places(worked)
    out = []
    for i, claim in enumerate(answer.claims, start=1):
        cited = [excerpts[n - 1] for n in claim.citations if 1 <= n <= len(excerpts)]
        others = [e for e in excerpts if e.n not in claim.citations]
        duration = claim_duration(claim.text)
        stated = [f for f in parse_figures(claim.text) if f.checked]
        checks = [check_figure(f, claim.text, duration, cited, others, calculated) for f in stated]
        proven = [c.figure for c in checks if c.supported]
        for k, c in enumerate(checks):
            if not c.supported and from_own_figures(c.figure, [f for f in proven if f is not c.figure]):
                checks[k] = FigureCheck(c.figure, DERIVED, None, "worked out from the claim's own figures")
        out.append(ClaimNumbers(i, claim.text, checks))
    return out
