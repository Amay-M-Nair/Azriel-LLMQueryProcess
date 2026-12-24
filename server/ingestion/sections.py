"""Which part of a 10-K or 10-Q each stretch of a filing's text belongs to (ROADMAP 4.1).

`sections(text, form)` splits the text `document_loader.html_text` gives into named sections ("Risk Factors", "MD&A").
The two forms number their Items differently, so a section is a name, never a number. Text before the first Item is
"Cover".

1. **Item headings:** a line that starts "Item 7." and goes on with that Item's own title, which keeps out page headers
   and sentences that mention an Item.
2. **Not the table of contents:** page-numbered lines, or a line with page-numbered entries under it. Of what is left,
   the longest run of Items in order is kept, preferring the later of two candidates: a contents entry comes before the
   real heading.
3. **Items that only point elsewhere:** JPMorgan and Chevron file their MD&A and statements as a separate block. Inside
   such an Item, an Exhibits Item and the Cover, the block's own headings start sections too (`_RELOCATED`).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

COVER = "Cover"

# (the Item as the form numbers it, section name, title pattern), in the order the Items must appear.
_TEN_K = [
    ("1", "Business", r"business"),
    ("1A", "Risk Factors", r"risk\s+factors"),
    ("1B", "Unresolved Staff Comments", r"unresolved\s+staff"),
    ("1C", "Cybersecurity", r"cybersecurity"),
    ("2", "Properties", r"properties"),
    ("3", "Legal Proceedings", r"legal\s+proceedings"),
    ("4", "Mine Safety Disclosures", r"mine\s+safety"),
    ("5", "Market for Common Equity", r"market\s+for"),
    ("6", "Reserved", r"\[?\s*reserved|selected\s+financial\s+data"),
    ("7", "MD&A", r"management.s\s+discussion"),
    ("7A", "Market Risk", r"quantitative\s+and\s+qualitative"),
    ("8", "Financial Statements", r"(consolidated\s+)?financial\s+statements"),
    ("9", "Changes in Accountants", r"changes\s+in\s+and\s+disagreements"),
    ("9A", "Controls and Procedures", r"controls\s+and\s+procedures"),
    ("9B", "Other Information", r"other\s+information"),
    ("9C", "Foreign Jurisdictions", r"disclosure\s+regarding\s+foreign"),
    ("10", "Directors and Governance", r"directors"),
    ("11", "Executive Compensation", r"executive\s+compensation"),
    ("12", "Security Ownership", r"security\s+ownership"),
    ("13", "Related Transactions", r"certain\s+relationships"),
    ("14", "Accountant Fees", r"principal\s+account"),
    ("15", "Exhibits", r"exhibits?"),
    ("16", "Form 10-K Summary", r"form\s+10-k\s+summary"),
]
_TEN_Q = [
    ("I-1", "Financial Statements", r"((condensed|consolidated)\s+)*financial\s+statements"),
    ("I-2", "MD&A", r"management.s\s+discussion"),
    ("I-3", "Market Risk", r"quantitative\s+and\s+qualitative"),
    ("I-4", "Controls and Procedures", r"controls\s+and\s+procedures"),
    ("II-1", "Legal Proceedings", r"legal\s+proceedings"),
    ("II-1A", "Risk Factors", r"risk\s+factors"),
    ("II-2", "Unregistered Sales and Repurchases", r"unregistered\s+sales|issuer\s+purchases"),
    ("II-3", "Defaults Upon Senior Securities", r"defaults\s+upon"),
    ("II-4", "Mine Safety Disclosures", r"mine\s+safety"),
    ("II-5", "Other Information", r"other\s+information"),
    ("II-6", "Exhibits", r"exhibits?"),
]
ITEMS = {"10-K": _TEN_K, "10-Q": _TEN_Q}

# "Item 7." / "ITEM 7. |" / "Item 7 —" / "Item 1.Financial" / "Item 1A |"
_ITEM_LINE = re.compile(r"^item\s*(\d{1,2}[a-c]?)\s*(?:[.:—–-]\s*)?(?:\|\s*)?(.+)$", re.IGNORECASE)
# A contents entry ends with its page: "| 24", "| 9-31", "| 70 through 107".
_PAGE_END = re.compile(r"\|\s*\d{1,3}(\s*([-–]|through|to)\s*\d{1,3})?\s*$")
# ...or has it on the next line by itself (Microsoft's contents).
_PAGE_ALONE = re.compile(r"^\s*\d{1,3}\s*$")

# Headings of the blocks a pointer Item sends the reader to, matched against a whole line, before any " | " cell.
_UNAUDITED = r"(\s*\(unaudited\))?:?"
_RELOCATED = [
    ("MD&A", r"management.s\s+discussion\s+and\s+analysis(\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?:?"),
    # JPMorgan opens its MD&A with this table, outside any Item in its 10-K.
    ("MD&A", r"(three-year\s+summary\s+of\s+)?consolidated\s+financial\s+highlights" + _UNAUDITED),
    ("Financial Statements", r"reports?\s+of\s+independent\s+registered\s+public\s+accounting\s+firm.*"),
    ("Financial Statements", r"reports?\s+of\s+management"),
    ("Financial Statements", r"notes\s+to\s+(the\s+)?consolidated\s+financial\s+statements" + _UNAUDITED),
    ("Financial Statements", r"consolidated\s+financial\s+statements:?"),
    # Plural only: Chevron's MD&A has a part called "Consolidated Statement of Income".
    ("Financial Statements", r"consolidated\s+statements\s+of\s+income" + _UNAUDITED),
    ("Financial Statements", r"glossary\s+of\s+terms\s+and\s+acronyms"),
    ("Market for Common Equity", r"five-year\s+stock\s+performance"),        # JPMorgan's Item 5 points here
]
# A relocated section shorter than this is a list naming those blocks, not the block itself.
_RELOCATED_MIN_CHARS = 1000
# What an Item that only points elsewhere says, near its start.
_POINTER = re.compile(
    r"appears?\s+on\s+pages?|is\s+presented\s+in|(is|are)\s+(included|contained|set\s+forth)\s+(in|on)|"
    r"refer\s+to|incorporated\s+(herein\s+)?by\s+reference",
    re.IGNORECASE,
)
_POINTER_WINDOW = 600
_TRAILING = {"Exhibits", "Form 10-K Summary"}


@dataclass(frozen=True)
class Section:
    name: str
    start: int          # character offsets into the filing's text
    end: int
    heading: str = ""   # the line that started it ("" for the Cover)


def _lines(text: str) -> list[tuple[int, str]]:
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, line))
        pos += len(line) + 1
    return out


def _is_contents(lines: list[tuple[int, str]], i: int) -> bool:
    """A relocated block's heading that is a contents entry: page-numbered itself (on its line or the next), or with
    page-numbered entries under it."""
    if _PAGE_END.search(lines[i][1]):
        return True
    following = [line for _, line in lines[i + 1:i + 4]]
    if following and _PAGE_ALONE.match(following[0]):
        return True
    return sum(bool(_PAGE_END.search(line)) for line in following) >= 2


_CONTENTS_LOOKAHEAD = 60
_STATEMENTS = re.compile(r"financial\s+statements", re.IGNORECASE)


def _leads_contents(lines: list[tuple[int, str]], i: int) -> bool:
    """An Item heading that is a contents entry: page-numbered itself, or with mostly page-numbered lines before the
    next Item. The next few lines alone are not enough: Apple's real Item 8 opens with an index of its statements. Those
    of Boeing and Coca-Cola run for a page, with every note in them: no other Item near tells them from the contents."""
    if _PAGE_END.search(lines[i][1]):
        return True
    paged = total = 0
    for _, line in lines[i + 1:i + 1 + _CONTENTS_LOOKAHEAD]:
        if _ITEM_LINE.match(line.strip()):
            break
        total += 1
        paged += bool(_PAGE_END.search(line) or _PAGE_ALONE.match(line))
    else:
        if _STATEMENTS.search(lines[i][1]):
            return False
    return paged >= 2 and paged * 2 >= total


def _candidates(lines, items):
    """(position in `items`, character offset, line) for every heading-like line."""
    patterns = [re.compile(title, re.IGNORECASE) for _, _, title in items]
    numbers = [key.split("-")[-1].upper() for key, _, _ in items]
    found = []
    for i, (pos, line) in enumerate(lines):
        m = _ITEM_LINE.match(line.strip())
        if not m or len(line) > 300:
            continue
        number, title = m.group(1).upper(), m.group(2).strip()
        for k, (n, pattern) in enumerate(zip(numbers, patterns)):
            if n == number and pattern.match(title) and not _leads_contents(lines, i):
                found.append((k, pos, line))
    return found


def _ordered(candidates):
    """The longest run of candidates whose Items are in order, preferring later candidates where two runs are as long.
    """
    best: list[tuple[int, int]] = []          # (length, previous index)
    for i, (k, _, _) in enumerate(candidates):
        length, previous = 1, -1
        for j in range(i):
            if candidates[j][0] < k and best[j][0] + 1 >= length:
                length, previous = best[j][0] + 1, j
        best.append((length, previous))
    if not best:
        return []
    end = max(range(len(best)), key=lambda i: (best[i][0], i))
    chain = []
    while end != -1:
        chain.append(candidates[end])
        end = best[end][1]
    return chain[::-1]


def sections(text: str, form: str) -> list[Section]:
    """The filing's sections, in order, covering the text from 0 to len(text)."""
    items = ITEMS.get(form)
    if items is None:
        return [Section(COVER, 0, len(text))] if text else []
    lines = _lines(text)
    starts = [(pos, items[k][1], line.strip()) for k, pos, line in _ordered(_candidates(lines, items))]

    # Where the Item says only where its content is, the content's own headings count.
    relocated = [(name, re.compile(p, re.IGNORECASE)) for name, p in _RELOCATED]
    open_to_relocation = []                   # (start, end) ranges where they may start a section
    bounds = [0] + [s[0] for s in starts] + [len(text)]
    names = [COVER] + [s[1] for s in starts]
    for (start, end), name in zip(zip(bounds, bounds[1:]), names):
        body = text[start:end]
        first = body.split("\n", 1)[1] if "\n" in body else ""
        if name == COVER or name in _TRAILING or _POINTER.search(first[:_POINTER_WINDOW]):
            open_to_relocation.append((start, end))
    extra = []
    for i, (pos, line) in enumerate(lines):
        head = line.split(" | ", 1)[0].strip()
        if not head or len(head) > 120 or _is_contents(lines, i):
            continue
        if not any(a <= pos < b for a, b in open_to_relocation):
            continue
        for name, pattern in relocated:
            if pattern.fullmatch(head):
                extra.append((pos, name, line.strip(), True))
                break
    found = _merge(sorted([(pos, name, line, False) for pos, name, line in starts] + extra), len(text))
    # A relocated section too short to be the block itself is dropped, and what it cut off rejoins.
    keep = [(s.start, s.name, s.heading, relocated_) for s, relocated_ in found
            if not (relocated_ and s.end - s.start < _RELOCATED_MIN_CHARS)]
    return [s for s, _ in _merge(keep, len(text))]


def _merge(starts, length):
    """Sections from their starts, a repeated name (a page header) continuing the section it repeats, each with whether
    a relocated heading began it."""
    out: list[tuple[Section, bool]] = []
    previous_end, current, heading, relocated_ = 0, COVER, "", False
    for pos, name, line, is_relocated in starts:
        if name == current:
            continue
        if pos > previous_end:
            out.append((Section(current, previous_end, pos, heading), relocated_))
        previous_end, current, heading, relocated_ = pos, name, line, is_relocated
    out.append((Section(current, previous_end, length, heading), relocated_))
    return [(s, r) for s, r in out if s.end > s.start]


def section_at(found: list[Section], position: int) -> str:
    """The name of the section holding a character offset."""
    i = bisect_right([s.start for s in found], position) - 1
    return found[max(i, 0)].name if found else COVER


def section_of(found: list[Section], start: int, end: int) -> str:
    """The section holding most of the stretch [start, end). An unlocated stretch (-1) is the first section's."""
    if start < 0 or end <= start:
        return section_at(found, max(start, 0))
    first = max(bisect_right([s.start for s in found], start) - 1, 0)
    best, most = COVER, -1
    for s in found[first:]:
        if s.start >= end:
            break
        overlap = min(end, s.end) - max(start, s.start)
        if overlap > most:
            best, most = s.name, overlap
    return best
