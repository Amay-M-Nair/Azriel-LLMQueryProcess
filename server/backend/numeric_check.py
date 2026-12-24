"""Is every figure a claim states printed in the excerpts it cites? (ROADMAP 7.3)

A deterministic check: no model is called. Each figure a claim states is looked for
among the figures its cited excerpts print, and it counts as found only when the
printed figure is the same figure in every way the filing says:

- **value and scale:** "$478.8 billion", "$478,834 million" and a cell "478,834" under
  "(in millions)" are one figure, to the coarser rounding (`utils.numbers`);
- **unit:** a percentage only matches a percentage, a dollar amount does not match a
  cell whose column counts shares ("Aggregate number of shares to be sold", NEO R4);
- **period:** a claim about the three months does not match a nine-month column. A
  column's period comes from the stored table's header rows (4.2, `db.tables`), or the
  words around a figure in prose, or an XBRL fact's dates;
- **direction:** "decreased 2.4%" does not match a change the filing prints as an
  increase (a change column's sign, a "rose" before the figure, a worked difference);
- **company:** a figure printed only in another company's filing is not this one's;
- **row:** a table figure counts only under a row label the claim names (sharing a
  word, or an acronym of words it spells out: "LCR" for "liquidity coverage ratio").

A figure is also supported when it is arithmetic on figures the excerpts print: the
calculator's result (6.1) whose inputs the cited excerpts hold, the difference or
change between two neighbouring cells of one row in the same period, or the
difference or change between two other figures the claim itself states.

When a figure is not in the cited excerpts the check says what it found instead: the
same figure in another unit, period, direction, company or row, in an excerpt the
claim does not cite (a wrong citation), or nowhere.

Not checked: whether a column's *year* is the claim's year (a company's fiscal year is
not the calendar year, and a header's years alone would raise false alarms), and the
words of a claim that has no figure. The claim checker (7.2) reads those.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from db.tables import StoredTable
from schemas import Answer
from utils import config, numbers

# --- What a figure's check says ------------------------------------------------------------------

FOUND = "found"                        # printed in a cited excerpt, the same in every way
CALCULATOR = "calculator"              # the calculator's result, from figures the cited excerpts hold
DERIVED = "derived"                    # a difference or change between printed figures
WRONG_UNIT = "wrong_unit"              # printed, but as another kind of figure (shares, a percentage, dollars)
WRONG_COLUMN = "wrong_column"          # printed, but for another period (nine months for three)
WRONG_DIRECTION = "wrong_direction"    # printed, but as a change the other way
WRONG_COMPANY = "wrong_company"        # printed, but only in another company's filing
WRONG_ROW = "wrong_row"                # printed, but only under rows the claim does not name
CALCULATOR_INPUTS = "calculator_inputs"  # the calculator's result, from figures the cited excerpts do not hold
UNCITED = "uncited"                    # printed in another excerpt the answer was given, not a cited one
NOT_FOUND = "not_found"                # printed in none of the excerpts
SUPPORTED = (FOUND, CALCULATOR, DERIVED)

SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
COUNT_WORDS = ("shares", "share", "employees", "employee", "people", "associates", "units", "clubs", "stores",
               "patients", "customers", "barrels", "locations", "countries", "members", "subscribers", "accounts")

_HYPHENS = "-\u2010\u2011\u2012\u2013\u2014"
_SCALE_AFTER = re.compile(r"^\s*(thousand|million|billion|trillion)s?\b", re.IGNORECASE)
_PERCENT_AFTER = re.compile(r"^\s*(?:%|percent\b|per\s+cent\b|percentage\s+points?\b)", re.IGNORECASE)
_DOLLARS_AFTER = re.compile(r"^\s*(?:dollars|usd)\b", re.IGNORECASE)
_DURATION_WORD_AFTER = re.compile(rf"^\s*[{_HYPHENS}]?\s*(?:weeks?|months?|years?|days?|quarters?|segments?)\b",
                                  re.IGNORECASE)
_DURATION_RANGE_AFTER = re.compile(rf"^\s*[{_HYPHENS}]?\s*(?:or|to|and)\s+\d+\s*[{_HYPHENS}]?\s*"
                                   r"(?:weeks?|months?|years?|days?)\b", re.IGNORECASE)      # the 52 in "52- or 53-week"
_COUNT = re.compile(r"\b(?:" + "|".join(COUNT_WORDS) + r")\b", re.IGNORECASE)
_PER_SHARE = re.compile(r"\bper\s+(?:diluted\s+|basic\s+)?share\b", re.IGNORECASE)
_UNSCALED_ROW = re.compile(r"\bper\s+(?:diluted\s+|basic\s+)?share\b|\bratio\b", re.IGNORECASE)
_TABLE_SCALE = re.compile(r"\bin\s+(thousands|millions|billions)\b", re.IGNORECASE)
_PERCENT_HEADER = re.compile(r"%|\bpercent", re.IGNORECASE)
_CHANGE_HEADER = re.compile(r"\bchange\b|\bincrease\b|\bdecrease\b|\bvariance\b|\binc\.?\s*\(dec", re.IGNORECASE)
_QUARTER_TOKEN = re.compile(r"\b[1-4]Q\d\d\b")
_SENTENCE_END = re.compile(r"(?<=[a-z0-9)%])\.\s+(?=[A-Z])")        # not after "U.S." or an initial
_UP = re.compile(r"\b(?:increas\w*|gr[eo]w\w*|rose|rise[sn]?|rising|higher|up|gain(?:ed|s)?|improv\w*)\b", re.IGNORECASE)
_DOWN = re.compile(r"\b(?:decreas\w*|declin\w*|fell|fall(?:s|ing)?|lower|down|dropp?\w*|reduc\w*)\b", re.IGNORECASE)
_LEVEL_BETWEEN = re.compile(r"\b(?:to|from|of|totall?ing|reaching)\b", re.IGNORECASE)


# --- A figure as a claim states it ---------------------------------------------------------------------

@dataclass(frozen=True)
class ClaimFigure:
    written: str              # as the claim writes it: "$478.8 billion", "4.4%", "200,000"
    value: float              # as written, unsigned
    places: int               # decimals as written
    scale: float              # the scale word after it: 1e6 for "million"; 1 when none
    unit: str | None          # "usd" ($ or "dollars"), "percent", "count" (shares, employees, ...), or None
    direction: int | None     # +1 after "rose", -1 after "fell", None when the claim says neither
    at: int = 0               # where the number starts in the text

    @property
    def base(self) -> float:
        return self.value * self.scale

    @property
    def tolerance(self) -> float:
        return 0.5 * 10 ** -self.places * self.scale


def direction_before(text: str, at: int) -> int | None:
    """+1 or -1 when the words just before position `at` say a figure rose or fell ("increased $5.8 billion",
    "down 2%"); None when they say neither, or when a "to" or "from" in between makes it a level ("rose 3% to
    $10 billion": $10 billion is where it rose to, not by how much)."""
    window = text[max(0, at - 60):at]
    cut = max(window.rfind(". "), window.rfind(";"), window.rfind(":"))
    window = window[cut + 1:]
    found = [(m.end(), +1) for m in _UP.finditer(window)] + [(m.end(), -1) for m in _DOWN.finditer(window)]
    if not found:
        return None
    end, sign = max(found)
    return None if _LEVEL_BETWEEN.search(window[end:]) else sign


def read_figures(text: str) -> list[ClaimFigure]:
    """Every figure `text` states, each with the unit, scale and direction written beside it.

    Durations ("53 weeks", "52- or 53-week") are not figures, nor are the years, days and form names that
    `utils.numbers` leaves out.
    """
    out = []
    for value, places, written, at in numbers.numbers_in(text):
        if not numbers.is_figure(text, written, places, at):
            continue
        end = at + len(written)
        after = text[end:end + 60]
        if _DURATION_WORD_AFTER.match(after) or _DURATION_RANGE_AFTER.match(after):
            continue
        scaled = _SCALE_AFTER.match(after)
        scale = SCALE_WORDS[scaled.group(1).lower()] if scaled else 1.0
        beyond = after[scaled.end():] if scaled else after
        dollar = text[max(0, at - 2):at].endswith("$")
        percent = _PERCENT_AFTER.match(after)
        if percent:
            unit = "percent"
        elif dollar or _DOLLARS_AFTER.match(beyond):
            unit = "usd"
        elif _COUNT.search(beyond[:30]) and not _PER_SHARE.match(beyond.strip()):
            unit = "count"
        else:
            unit = None
        stop = end + (percent.end() if percent else scaled.end() if scaled else 0)
        out.append(ClaimFigure(text[at - (1 if dollar else 0):stop].strip(), value, places,
                               1.0 if unit == "percent" else scale, unit, direction_before(text, at), at))
    return out


def checkable(fig: ClaimFigure) -> bool:
    """A small whole number with no unit ("3 segments", "Item 7") says too little to look for."""
    return bool(fig.places or fig.value >= 10 or fig.unit or fig.scale != 1.0)


def period_of_text(text: str) -> str | None:
    """The period words name: 3M, 6M, 9M, FY, or Q4 (the year less nine months); None for none, or several."""
    t = text.lower()
    for hyphen in _HYPHENS:
        t = t.replace(hyphen, " ")
    found = set()
    if re.search(r"three and (?:six|nine) months|three, six and nine months", t):
        return None
    if re.search(r"nine months|first nine|year to date|\bytd\b", t):
        found.add("9M")
    if re.search(r"six months|first half|first six", t):
        found.add("6M")
    if re.search(r"three months|third quarter|second quarter|first quarter|quarter ended|\bq[123]\b", t):
        found.add("3M")
    if re.search(r"fourth quarter|\bq4\b", t):
        found.add("Q4")
    if not found and re.search(r"fiscal year ended|year ended|years ended|full year|twelve months|fiscal 20\d\d\b"
                               r"|\bfy\d*\b", t):
        found.add("FY")
    return found.pop() if len(found) == 1 else None


# --- A figure as an excerpt prints it --------------------------------------------------------------------

@dataclass(frozen=True)
class Printed:
    excerpt: int              # its excerpt's number (0 for the calculator)
    value: float              # signed: a change printed in parentheses is negative
    places: int
    scale: float | None       # what it is a multiple of (1e6 under "in millions"); None when nothing says
    unit: str | None
    period: str | None        # 3M, 6M, 9M, FY; None when nothing says
    label: str                # the row's label, the sentence it is in, or the fact's description
    direction: int | None = None   # +1 or -1 for a change, when its sign or words say which
    column: str = ""          # a table cell's column header
    inputs: tuple[numbers.Figure, ...] = ()    # a calculator result's inputs

    @property
    def base(self) -> float | None:
        return None if self.scale is None else abs(self.value) * self.scale


def table_scale(table: StoredTable) -> float | None:
    """What the table's figures are multiples of, from its caption and first header rows ("(in millions)")."""
    found = _TABLE_SCALE.search(" ".join([table.caption, *(c for row in table.header[:3] for c in row)]))
    return {"thousands": 1e3, "millions": 1e6, "billions": 1e9}[found.group(1).lower()] if found else None


def label_period(label: str) -> str | None:
    """The period one header label names ("Three Months Ended", "3Q25", "Year Ended June 30"), or None."""
    t = label.lower()
    found = {key for words, key in (("nine months", "9M"), ("six months", "6M"), ("three months", "3M"),
                                    ("13 weeks", "3M"), ("39 weeks", "9M"), ("26 weeks", "6M")) if words in t}
    if _QUARTER_TOKEN.search(label):
        found.add("3M")
    if re.search(r"years? ended|fiscal year|twelve months|52 weeks|53 weeks", t):
        found.add("FY")
    return found.pop() if len(found) == 1 else None


def column_labels(table: StoredTable, j: int, cells: int) -> list[str]:
    """The header text over value column `j` of a row of `cells` values, top row first.

    A header row lines up with the values when it has one entry per value, or one more for the label column.
    A shorter row spans equal groups of columns: after a label cell, unless its first entry itself names a
    period ("Three Months Ended | Nine Months Ended" has no label cell). A single entry after a label cell may
    span only some columns (JPMorgan's "Nine months ended" over the last two of seven), so it is not used.
    """
    out = []
    for row in table.header[:4]:
        n = len(row)
        if n == cells + 1:
            out.append(row[j + 1])
        elif n == cells:
            out.append(row[j])
        elif 0 < n < cells:
            lead = 0 if label_period(row[0]) else 1
            groups = n - lead
            if groups >= (1 if lead == 0 else 2) and cells % groups == 0:
                out.append(row[lead + j // (cells // groups)])
    return out


def column_period(labels: list[str], form: str) -> str | None:
    """The column's period from its labels, the lowest (most specific) first: "3Q25" under "Nine months ended"
    is the quarter. A 10-K's year columns are full years."""
    for label in reversed(labels):
        if found := label_period(label):
            return found
    if form == "10-K" and re.search(r"\b(?:19|20)\d\d\b", " ".join(labels)):
        return "FY"
    return None


def cell_unit(cell: str, header: str, label: str, dollars: bool = False) -> str | None:
    """What a cell counts: its own "$" or "%", else its column header, else its row label. A row or table in
    dollars ("(Dollars in Millions)" over "Sales to customers") counts no customers."""
    if "%" in cell:
        return "percent"
    if "$" in cell:
        return "usd"
    if _PERCENT_HEADER.search(header):
        return "percent"
    if _PER_SHARE.search(header) or _PER_SHARE.search(label):
        return "usd"
    if _COUNT.search(header):                                # "Number of Shares" beside "Amount"
        return "count"
    if dollars:
        return "usd"
    if _COUNT.search(label):
        return "count"
    return None


def sign_of(value: float) -> int | None:
    return None if value == 0 else (1 if value > 0 else -1)


_FACT_PERIOD = re.compile(r"Period: ([^.]*)\.")
_FACT_CHANGE = re.compile(r"\s*(an increase|a decrease) of\b")          # `backend.facts.FactHit.shown`


def fact_printed(n: int, text: str) -> list[Printed]:
    """An XBRL fact excerpt (`backend.facts.FactHit.text`): its one value, for the period its dates give.

    Only the fact's own "Period:" is read for the period: the line naming the filing ("... 10-Q for fiscal 2026
    Q3") says which filing it is from, not what the figure covers.
    """
    value_part = text.rsplit("Value:", 1)[-1]
    figures = read_figures(value_part)
    if not figures:
        return []
    fig = figures[0]
    negative = value_part.strip().startswith(("-", "\u2212", "("))
    period, change = _FACT_PERIOD.search(text), _FACT_CHANGE.match(value_part)
    return [Printed(n, -fig.value if negative else fig.value, fig.places, 1.0 if fig.unit == "percent" else fig.scale,
                    fig.unit, period_of_text(period.group(1)) if period else None, text[:400],
                    direction=(1 if change.group(1) == "an increase" else -1) if change else None)]


def prose_printed(n: int, text: str, skip_table_lines: bool) -> list[Printed]:
    """The figures an excerpt prints in its own words, each with the sentence it is in and the one before.

    A line of cells joined by " | " is a table row: it is skipped when the stored table already gave the
    excerpt's rows, and otherwise read here with no scale (the table's heading said it, not the line).
    """
    if text.startswith("XBRL fact"):
        return fact_printed(n, text)
    out = []
    for line in text.split("\n"):
        cells = " | " in line
        if cells and skip_table_lines:
            continue
        for fig in read_figures(line):
            if not checkable(fig):
                continue
            starts = [m.end() for m in _SENTENCE_END.finditer(line, 0, fig.at)]
            lo = max(starts[-2] if len(starts) > 1 else 0, fig.at - 300, 0)
            stop = _SENTENCE_END.search(line, fig.at)
            sentence = line[lo:stop.start() if stop else len(line)][:400].strip()
            scale = None if cells else (1.0 if fig.unit == "percent" else fig.scale)
            out.append(Printed(n, fig.value, fig.places, scale, fig.unit, period_of_text(sentence), sentence,
                               None if cells else fig.direction))
        for value in word_percent(line):
            out.append(Printed(n, value, 0, 1.0, "percent", period_of_text(line), line.strip()[:400]))
    return out


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_WORD_NUMBER = {w: float(i) for i, w in enumerate(_ONES)} | {w: float(v) for w, v in _TENS.items()}
_WORD_PERCENT = re.compile(rf"\b((?:{'|'.join(_TENS)})[{_HYPHENS} ][a-z]+|[a-z]+)\s+percent\b", re.IGNORECASE)


def word_percent(text: str) -> list[float]:
    """Percentages written in words: "eight percent higher", "twenty-one percent"."""
    out = []
    for m in _WORD_PERCENT.finditer(text):
        words = re.split(rf"[{_HYPHENS} ]", m.group(1).lower())
        if all(w in _WORD_NUMBER for w in words) and (len(words) == 1 or words[0] in _TENS):
            out.append(sum(_WORD_NUMBER[w] for w in words))
        elif words[-1] in _WORD_NUMBER:                    # "twenty percent" read as ("twenty-", ...) failed
            out.append(_WORD_NUMBER[words[-1]])
    return out


@dataclass
class Excerpt:
    """One excerpt the answer was given, as the verifier reads it: its text, and every figure it prints."""

    n: int
    text: str
    form: str = ""
    start_char: int = -1
    end_char: int = -1
    tables: list[StoredTable] = field(default_factory=list)
    ticker: str = ""
    printed: list[Printed] = field(init=False)
    rows: list[list[Printed]] = field(init=False)          # the table cells, row by row, for derived figures

    def __post_init__(self) -> None:
        self.printed, self.rows = [], []
        for table in self.tables:
            scale = table_scale(table)
            in_dollars = bool(re.search(r"\bdollars\b", " ".join([table.caption, *(c for r in table.header[:3] for c in r)]),
                                        re.IGNORECASE))       # "(Dollars in Millions)"; a "$" cell is one column's
            for row in table.rows:
                if not self.holds(row.start_char, row.end_char):
                    continue
                cells, dollars = [], in_dollars
                for j, (cell, value) in enumerate(zip(row.cells, row.values)):
                    if value is None:
                        continue
                    labels = column_labels(table, j, len(row.cells))
                    header = " / ".join(x for x in labels if x and len(x) <= 80)   # a long one is a data row in disguise
                    unit = cell_unit(cell, header, row.label, dollars and not _PERCENT_HEADER.search(header))
                    decimals = re.search(r"\.(\d+)", cell)
                    change = bool(_CHANGE_HEADER.search(header) or _CHANGE_HEADER.search(row.label))
                    cells.append(Printed(self.n, value, len(decimals.group(1)) if decimals else 0,
                                         1.0 if unit == "percent" or _UNSCALED_ROW.search(row.label) else scale, unit,
                                         column_period(labels, self.form), row.label,
                                         sign_of(value) if change else None, header))
                if cells:
                    self.rows.append(cells)
                    self.printed += cells
        self.printed += prose_printed(self.n, self.text, skip_table_lines=bool(self.rows))

    def holds(self, start: int, end: int) -> bool:
        """A stored row is this excerpt's when at least half of its text lies inside the excerpt's."""
        if self.start_char < 0 or start < 0 or end <= start:
            return False
        return 2 * (min(end, self.end_char) - max(start, self.start_char)) >= end - start


# --- Matching ------------------------------------------------------------------------------------------------

def agrees(fig: ClaimFigure, p: Printed) -> bool:
    """The same number, to the coarser rounding, in the scale both are known in (or, if the printed one's is
    unknown, in any of the usual scales)."""
    if fig.unit == "percent":
        return p.unit == "percent" and abs(fig.value - abs(p.value)) <= max(fig.tolerance, 0.5 * 10 ** -p.places) + 1e-9
    if p.unit == "percent":
        return False
    if p.base is not None and (fig.scale != 1.0 or fig.unit == "usd" or p.scale == 1.0):
        return abs(fig.base - p.base) <= max(fig.tolerance, 0.5 * 10 ** -p.places * (p.scale or 1.0)) + 1e-9
    return numbers.same((fig.value, fig.places), (abs(p.value), p.places))


def unit_ok(fig: ClaimFigure, p: Printed) -> bool:
    return fig.unit is None or p.unit is None or fig.unit == p.unit


def period_ok(period: str | None, p: Printed) -> bool:
    return period in (None, "Q4") or p.period is None or period == p.period


def direction_ok(fig: ClaimFigure, p: Printed) -> bool:
    return fig.direction is None or p.direction is None or fig.direction == p.direction


_STOP = {"total", "and", "the", "for", "per", "from", "net", "with", "its", "than", "was", "were"}


def words_of(text: str) -> set[str]:
    """Content words on their first six letters ("revenues" meets "revenue", "repurchased" meets "Repurchase"),
    without footnote marks like "(a)"."""
    return {w[:6] for w in re.findall(r"[a-z]{3,}", re.sub(r"\([a-z0-9]\)", " ", text.lower())) if w not in _STOP}


def acronym_of(label: str, claim: str) -> bool:
    """The label holds an acronym ("LCR", "HQLA") of consecutive words the claim spells out."""
    initials = "".join(w[0] for w in re.findall(r"[a-z]+", claim.lower()))
    return any(a.lower() in initials for a in re.findall(r"\b[A-Z]{3,}\b", label))


def row_named(claim: str, p: Printed) -> bool:
    """A table cell's row is one the claim names. Prose, a fact and a label with no content word ("U.S.") pass."""
    if not p.column and not p.label:
        return True
    label = words_of(p.label)
    return not label or bool(label & words_of(claim)) or acronym_of(p.label, claim)


def names_row(claim: str, label: str) -> bool:
    """The claim names the row outright: at least 60% of the label's content words are in it."""
    label_words = words_of(label)
    return bool(label_words) and len(label_words & words_of(claim)) / len(label_words) >= 0.6


def companies_in(text: str) -> set[str]:
    """The tracked companies a text names, by any of their names ("J&J", "Johnson & Johnson")."""
    t = text.lower()
    return {ticker for ticker, names in config.COMPANY_NAMES.items()
            if any(re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", t) for name in names)}


def calculator_results(worked: list[str] | tuple[str, ...]) -> list[Printed]:
    """Each calculator line's result ("Q4 ... = 478,834 - 364,357 = 114,477 million USD"), signed, with its inputs."""
    out = []
    for line in worked:
        parts = line.split(" = ")
        if len(parts) < 3:
            continue
        result = parts[-1].strip()
        found = numbers.numbers_in(result)
        if not found:
            continue
        value, places, _, _ = found[0]
        negative = result.startswith(("-", "\u2212", "("))
        scale = re.search(r"\b(thousand|million|billion|trillion)", result, re.IGNORECASE)
        unit = "percent" if ("%" in result or "percent" in result.lower()) else "usd" if "USD" in result else None
        out.append(Printed(0, -value if negative else value, places,
                           1.0 if unit == "percent" else SCALE_WORDS[scale.group(1).lower()] if scale else None,
                           unit, None, parts[0], sign_of(-value if negative else value),
                           inputs=tuple(numbers.figures_in(parts[-2]))))
    return out


def derived(rows: list[list[Printed]], claim: str) -> list[Printed]:
    """The difference, and the change in percent, between neighbouring cells of one period in a row the claim
    names. Tables put the newer period first, so the left cell is taken as the newer one; the change over
    the left cell's value is also kept, for a table that does it the other way."""
    out = []
    for row in rows:
        if not row or not names_row(claim, row[0].label):
            continue
        like = [c for c in row if c.unit != "percent"]
        for new, old in zip(like, like[1:]):
            if not new.value or not old.value or new.unit != old.unit or new.scale != old.scale:
                continue
            if new.period != old.period:
                continue
            gap = abs(new.value) - abs(old.value)
            out.append(Printed(new.excerpt, abs(gap), max(new.places, old.places), new.scale, new.unit, new.period,
                               new.label, sign_of(gap), new.column))
            out.append(Printed(new.excerpt, abs(gap) / abs(old.value) * 100, 6, 1.0, "percent", new.period, new.label,
                               sign_of(gap), new.column))
            out.append(Printed(new.excerpt, abs(gap) / abs(new.value) * 100, 6, 1.0, "percent", new.period, new.label,
                               sign_of(-gap), new.column))
    return out


def own_arithmetic(fig: ClaimFigure, others: list[ClaimFigure]) -> bool:
    """`fig` is the difference of two other figures the claim states, or the change from one to the other:
    "grew $3.5 billion, from $50.3 billion to $53.8 billion"."""
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            if "percent" in (a.unit, b.unit) or a.unit != b.unit:
                continue
            gap = abs(a.base - b.base)
            if fig.unit != "percent" and abs(fig.base - gap) <= max(fig.tolerance, a.tolerance, b.tolerance) + 1e-9:
                return True
            if fig.unit == "percent" and any(o.base and abs(fig.value - gap / o.base * 100) <= max(fig.tolerance, 0.05)
                                             for o in (a, b)):
                return True
    return False


# --- The check -------------------------------------------------------------------------------------------------

@dataclass
class FigureCheck:
    figure: ClaimFigure
    status: str
    evidence: Printed | None = None
    note: str = ""

    @property
    def supported(self) -> bool:
        return self.status in SUPPORTED


@dataclass
class ClaimNumbers:
    """One claim's figures, each checked."""

    claim: int
    text: str
    figures: list[FigureCheck]

    @property
    def verdict(self) -> str:
        """no_figures (nothing for this check to say), supported or unsupported."""
        if not self.figures:
            return "no_figures"
        return "supported" if all(f.supported for f in self.figures) else "unsupported"

    @property
    def problems(self) -> list[FigureCheck]:
        return [f for f in self.figures if not f.supported]


def _why_not(fig: ClaimFigure, p: Printed, claim: str, period: str | None, companies: set[str],
             tickers: dict[int, str]) -> list[str]:
    """What keeps a printed figure with the same number from being the claim's, most telling first."""
    out = []
    if companies and tickers.get(p.excerpt) and tickers[p.excerpt] not in companies:
        out.append(WRONG_COMPANY)
    if not unit_ok(fig, p):
        out.append(WRONG_UNIT)
    if not period_ok(period, p):
        out.append(WRONG_COLUMN)
    if not direction_ok(fig, p):
        out.append(WRONG_DIRECTION)
    if not row_named(claim, p):
        out.append(WRONG_ROW)
    return out


def _note(status: str, fig: ClaimFigure, p: Printed, period: str | None, companies: set[str],
          tickers: dict[int, str]) -> str:
    where = (p.column or p.label)[:70]
    return {
        WRONG_COMPANY: f"printed only in {tickers.get(p.excerpt)}'s filing, and the claim names "
                       f"{', '.join(sorted(companies))}",
        WRONG_UNIT: f"the claim states {fig.unit}; the filing prints {p.unit} there ({where})",
        WRONG_COLUMN: f"the claim is about {period}; the filing prints it for {p.period} ({where})",
        WRONG_DIRECTION: f"the claim says it {'rose' if fig.direction == 1 else 'fell'}; the filing says it "
                         f"{'rose' if p.direction == 1 else 'fell'} ({where})",
        WRONG_ROW: f"printed under \"{p.label[:70]}\", which the claim does not name",
    }[status]


def check_figure(fig: ClaimFigure, claim: str, period: str | None, cited: list[Excerpt], others: list[Excerpt],
                 calculator: list[Printed]) -> FigureCheck:
    """One figure of a claim, looked for in the excerpts the claim cites."""
    companies = companies_in(claim)
    tickers = {e.n: e.ticker for e in [*cited, *others]}
    candidates = [p for e in cited for p in e.printed if agrees(fig, p)]
    reasons = [(p, _why_not(fig, p, claim, period, companies, tickers)) for p in candidates]
    good = [p for p, why in reasons if not why]
    if good:
        return FigureCheck(fig, FOUND, max(good, key=lambda p: names_row(claim, p.label)))

    held = [p for e in cited for p in e.printed]
    short = None
    for result in calculator:
        if agrees(fig, result) and unit_ok(fig, result) and direction_ok(fig, result):
            lacking = [i for i in result.inputs if not any(numbers.same(i, (abs(p.value), p.places)) for p in held)]
            if not lacking:
                return FigureCheck(fig, CALCULATOR, result, "the calculator's result, from figures the cited excerpts hold")
            short = FigureCheck(fig, CALCULATOR_INPUTS, result,
                                f"the calculator worked it out from {', '.join(f'{v:,.{d}f}' for v, d in lacking)}, "
                                "which the cited excerpts do not hold")

    worked = [p for p in derived([r for e in cited for r in e.rows], claim)
              if agrees(fig, p) and unit_ok(fig, p) and period_ok(period, p) and direction_ok(fig, p)]
    if worked:
        return FigureCheck(fig, DERIVED, worked[0], "worked out from two cells of one row")

    if reasons:
        p, why = min(reasons, key=lambda pair: len(pair[1]))
        return FigureCheck(fig, why[0], p, _note(why[0], fig, p, period, companies, tickers))
    if short:
        return short
    elsewhere = [p for e in others for p in e.printed
                 if agrees(fig, p) and unit_ok(fig, p) and not _why_not(fig, p, claim, period, companies, tickers)]
    if elsewhere:
        return FigureCheck(fig, UNCITED, elsewhere[0],
                           f"printed in excerpt {elsewhere[0].excerpt}, which the claim does not cite")
    return FigureCheck(fig, NOT_FOUND, None, "")


def check_answer(answer: Answer, excerpts: list[Excerpt], worked: list[str] | tuple[str, ...] = ()) -> list[ClaimNumbers]:
    """Every claim of `answer`, its figures checked against the excerpts it cites (numbered from 1)."""
    calculator = calculator_results(worked)
    out = []
    for i, claim in enumerate(answer.claims, start=1):
        cited = [excerpts[n - 1] for n in claim.citations if 1 <= n <= len(excerpts)]
        others = [e for e in excerpts if e.n not in claim.citations]
        period = period_of_text(claim.text)
        stated = [f for f in read_figures(claim.text) if checkable(f)]
        checks = [check_figure(f, claim.text, period, cited, others, calculator) for f in stated]
        proven = [c.figure for c in checks if c.supported]
        for k, c in enumerate(checks):
            if not c.supported and own_arithmetic(c.figure, [f for f in proven if f is not c.figure]):
                checks[k] = FigureCheck(c.figure, DERIVED, None, "worked out from the claim's own figures")
        out.append(ClaimNumbers(i, claim.text, checks))
    return out
