"""The verdict on an answer: supported, partly unsupported, or declined (ROADMAP 7.4).

After the answer has been sent, two checks read each claim against the excerpts it cites:
- the **numeric verifier** (7.3, `backend.numeric_check`): exact about figures (value,
  unit, period, direction, company, row), silent about a claim with no figure;
- the **claim checker** (7.2, `backend.claim_check`, gpt-oss-20b): reads every claim,
  but is wrong about as often as right where it disagrees with the verifier on figures.

So the verifier decides claims that state figures and the checker decides the rest, and
each claim is marked:

| The claim | Its mark |
|---|---|
| has a figure the verifier finds nowhere it should be | **unsupported** (the verifier's reasons) |
| has no figure, and the checker says unsupported | **unsupported** |
| has figures all found, but the checker is not satisfied; or no figure and the checker says "partly" | **check**: a weak mark, never counted against the answer |
| anything else the checks pass | supported |
| neither check could read it | unchecked |

The answer is **partly unsupported** if any claim is unsupported, **declined** if it
declined, **unchecked** if a claim could not be checked (never called supported on the
strength of a check that did not run), and **supported** otherwise.

A claim is marked, never removed or reworded. The reasons shown to a reader are the
verifier's, which say where a figure is printed; the checker's own reason goes to the
trace only, since it is sometimes invented (NEO 7.2).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from backend import claim_check, numeric_check
from backend.numeric_check import ClaimNumbers
from schemas import Answer, ClaimCheck
from utils import logs

log = logs.get(__name__)

SUPPORTED, CHECK, UNSUPPORTED, UNCHECKED = "supported", "check", "unsupported", "unchecked"
MARKS = (SUPPORTED, CHECK, UNSUPPORTED, UNCHECKED)
ANSWER_SUPPORTED, ANSWER_PARTLY, ANSWER_DECLINED, ANSWER_UNCHECKED = (
    "supported", "partly unsupported", "declined", "unchecked")

#: What a reader is told about a claim only the checker objects to: not its reason, which may be invented.
CHECKER_ONLY = "A second reading did not find this in the passage it cites. Read the passage before relying on it."


@dataclass
class ClaimVerdict:
    claim: int                       # from 1
    status: str                      # one of MARKS
    reasons: list[str] = field(default_factory=list)       # what a reader is told
    by: str = "none"                 # verifier, checker, both or none
    detail: str = ""                 # the checker's own reason: the trace's, not the reader's


@dataclass
class Verdict:
    verdict: str
    claims: list[ClaimVerdict] = field(default_factory=list)
    reason: str = ""

    @property
    def counts(self) -> dict[str, int]:
        return {mark: sum(c.status == mark for c in self.claims) for mark in MARKS}

    def as_event(self) -> dict:
        """The `verdict` event (api/events.py), after the `answer` event."""
        return {"type": "verdict", "verdict": self.verdict, "counts": self.counts, "reason": self.reason,
                "claims": [{"n": c.claim, "status": c.status, "reasons": c.reasons, "by": c.by} for c in self.claims]}


def figure_reason(check: numeric_check.FigureCheck) -> str:
    """One line for the reader about a figure the verifier could not support."""
    if check.status == numeric_check.NOT_FOUND:
        return f"{check.figure.written} is not in the passages this claim cites"
    return f"{check.figure.written}: {check.note}"


def unconfirmed(numbers: ClaimNumbers) -> bool:
    """The verifier found the claim's figures, but nothing printed with them says which way a figure moved or
    what period it covers, where the claim says so. On that the checker, who read the words, has the last word."""
    claimed = numeric_check.period_of_text(numbers.text)
    for f in numbers.figures:
        printed = f.evidence
        if printed is None or printed.excerpt == 0:          # the calculator's: its inputs were checked
            continue
        if f.figure.direction is not None and printed.direction is None:
            return True
        if claimed is not None and printed.period is None and printed.direction is None:
            return True                                      # a change column is between periods, not of one
    return False


def claim_verdict(n: int, numbers: ClaimNumbers | None, check: ClaimCheck | None) -> ClaimVerdict:
    """One claim's mark, from the verifier's reading and the checker's; either may be missing."""
    objects = check is not None and check.verdict != "supported"
    detail = check.reason if objects else ""
    if numbers is not None and numbers.verdict == "unsupported":
        return ClaimVerdict(n, UNSUPPORTED, [figure_reason(f) for f in numbers.problems],
                            "both" if objects else "verifier", detail)
    if numbers is not None and numbers.figures:                     # every figure found where it should be
        if objects and check.verdict == "unsupported" and unconfirmed(numbers):
            return ClaimVerdict(n, UNSUPPORTED, [CHECKER_ONLY], "checker", detail)
        if objects:
            return ClaimVerdict(n, CHECK, [CHECKER_ONLY], "checker", detail)
        return ClaimVerdict(n, SUPPORTED, [], "both" if check is not None else "verifier")
    if check is None:                                               # no figure for the verifier, and no checker
        return ClaimVerdict(n, UNCHECKED, [], "verifier" if numbers is not None else "none")
    if not objects:
        return ClaimVerdict(n, SUPPORTED, [], "checker")
    if check.verdict == "unsupported" and numbers is not None:      # the verifier ran and saw no figure
        return ClaimVerdict(n, UNSUPPORTED, [CHECKER_ONLY], "checker", detail)
    return ClaimVerdict(n, CHECK, [CHECKER_ONLY], "checker", detail)


def decide(answer: Answer, numbers: list[ClaimNumbers] | None, checked: claim_check.Checked | None) -> Verdict:
    """The answer's verdict from the two readings. A reading that is missing, or does not have one entry per
    claim, counts as not having run."""
    if answer.declined or not answer.claims:
        return Verdict(ANSWER_DECLINED)
    count = len(answer.claims)
    numbers = numbers if numbers is not None and len(numbers) == count else None
    checks = checked.checks if checked is not None and checked.checks is not None else None
    checks = checks if checks is not None and len(checks) == count else None
    claims = [claim_verdict(i, numbers[i - 1] if numbers else None, checks[i - 1] if checks else None)
              for i in range(1, count + 1)]
    if numbers is None and checks is None:
        return Verdict(ANSWER_UNCHECKED, claims, "neither check could run")
    if any(c.status == UNSUPPORTED for c in claims):
        return Verdict(ANSWER_PARTLY, claims)
    if any(c.status == UNCHECKED for c in claims):
        return Verdict(ANSWER_UNCHECKED, claims, "some claims could not be checked")
    return Verdict(ANSWER_SUPPORTED, claims)


def excerpts_for(connect: Callable | None, answer: Answer, retrieved: list) -> list[numeric_check.Excerpt]:
    """The passages (and facts) the answer was given, as the verifier reads them, numbered from 1. The cited
    passages carry their stored tables, read in one query; a fact, never located in its filing, has none."""
    from db import tables

    cited = [n for n in answer.cited if 1 <= n <= len(retrieved) and retrieved[n - 1][0].start_char >= 0]
    stored: dict[int, list] = {}
    if cited and connect is not None:
        spans = [(retrieved[n - 1][0].accession, retrieved[n - 1][0].start_char, retrieved[n - 1][0].end_char)
                 for n in cited]
        with connect() as conn:
            stored = dict(zip(cited, tables.overlapping_many(conn, spans)))
    return [numeric_check.Excerpt(n, chunk.text, chunk.form, chunk.start_char, chunk.end_char, stored.get(n, []),
                                  chunk.ticker)
            for n, (chunk, _score) in enumerate(retrieved, start=1)]


def run(answer: Answer, retrieved: list, worked: list[str], provider, connect: Callable | None
        ) -> tuple[Verdict, claim_check.Checked | None]:
    """Read an answer both ways and decide. The checker's call runs while the stored tables are read, so the
    stage takes about one call. Neither check can take the answer down: a failure leaves it unread."""
    if answer.declined or not answer.claims:
        return Verdict(ANSWER_DECLINED), None
    texts = [claim_check.excerpt_of(chunk) for chunk, _score in retrieved]
    with ThreadPoolExecutor(1) as pool:
        model = pool.submit(claim_check.check, answer, texts, provider, worked)
        numbers = None
        try:
            numbers = numeric_check.check_answer(answer, excerpts_for(connect, answer, retrieved), worked)
        except Exception:  # noqa: BLE001 - the verdict only adds to the answer
            log.warning("the numeric check could not run", exc_info=True)
        checked = model.result()
    return decide(answer, numbers, checked), checked
