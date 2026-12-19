"""The verdict on an answer: supported, partly unsupported, or declined (ROADMAP 7.4).

Two checks read each claim against the excerpts it cites, and they are good at different things:
- the **numeric verifier** (7.3, `backend.numeric_check`) is exact about figures: that each is
  printed in a cited excerpt, in its unit and its column. It flags almost nothing that is not a
  real error, and cannot read a claim that has no figure.
- the **claim checker** (7.2, `backend.claim_check`, gpt-oss-20b) reads every claim, figures or not,
  but is wrong about as often as right when it disagrees with the verifier, and does not give the same
  answer twice about a borderline claim.

So the verifier is authoritative on figures and the checker on claims that have none, and a claim gets
one of three marks:
- **unsupported:** the verifier found a figure the cited excerpts do not hold, or (for a claim with
  no figure) the checker says the excerpts do not support it;
- **check:** only the checker is not satisfied, about a claim whose figures are all found; or it says
  "partly" of one with none. Shown as a weaker mark, never counted against the answer;
- **supported:** neither objects.

The answer's verdict is **partly unsupported** if any claim is unsupported, **supported** if none is,
**declined** if it declined, and **unchecked** when neither check could run. An answer is never called
supported on the strength of a check that did not happen.

A claim is flagged, never removed or reworded: the answer is the model's, and the reader decides.
The reasons shown are the verifier's, which say where a figure is printed. The checker's own reason
is kept in the trace but not shown as fact: it is sometimes invented (NEO 7.2).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from backend import claim_check, numeric_check
from backend.numeric_check import ClaimNumbers
from schemas import Answer
from utils import logs

log = logs.get(__name__)

SUPPORTED, CHECK, UNSUPPORTED, UNCHECKED = "supported", "check", "unsupported", "unchecked"
#: The answer's verdict, as the `verdict` event names it.
ANSWER_SUPPORTED, ANSWER_PARTLY, ANSWER_DECLINED, ANSWER_UNCHECKED = (
    "supported", "partly unsupported", "declined", "unchecked")

CHECKER_ONLY = ("Another reading of the cited passage did not find this claim in it. "
                "Read the passage before relying on it.")


@dataclass
class ClaimVerdict:
    claim: int                       # from 1, as the checks number them
    status: str                      # supported, check, unsupported or unchecked
    reasons: list[str] = field(default_factory=list)       # what to tell the reader
    by: str = "none"                 # which check said so: verifier, checker, both or none
    detail: str = ""                 # the checker's own reason, for the trace only


@dataclass
class Verdict:
    verdict: str
    claims: list[ClaimVerdict] = field(default_factory=list)
    reason: str = ""

    @property
    def counts(self) -> dict[str, int]:
        return {s: sum(c.status == s for c in self.claims) for s in (SUPPORTED, CHECK, UNSUPPORTED, UNCHECKED)}

    def as_event(self) -> dict:
        """The `verdict` event (api/events.py)."""
        return {"type": "verdict", "verdict": self.verdict, "counts": self.counts, "reason": self.reason,
                "claims": [{"n": c.claim, "status": c.status, "reasons": c.reasons, "by": c.by} for c in self.claims]}


def figure_reason(check: numeric_check.FigureCheck) -> str:
    """One line for a figure the verifier could not support."""
    where = {numeric_check.NOT_FOUND: "is not in the passages this claim cites"}.get(check.status)
    return f"{check.figure.written} {where}" if where else f"{check.figure.written}: {check.note}"


def claim_verdict(number: int, numeric: ClaimNumbers | None, check: object | None) -> ClaimVerdict:
    """One claim's mark from the verifier's reading and the checker's (either may be missing)."""
    figures = bool(numeric and numeric.figures)
    flagged = check is not None and check.verdict != "supported"            # type: ignore[attr-defined]
    detail = check.reason if flagged else ""                                  # type: ignore[attr-defined]
    if numeric is not None and numeric.verdict == "unsupported":
        return ClaimVerdict(number, UNSUPPORTED, [figure_reason(f) for f in numeric.problems],
                            "both" if flagged else "verifier", detail)
    if numeric is not None and figures:                                     # every figure is in its citations
        if flagged:
            return ClaimVerdict(number, CHECK, [CHECKER_ONLY], "checker", detail)
        return ClaimVerdict(number, SUPPORTED, [], "both" if check is not None else "verifier")
    if check is None and numeric is None:
        return ClaimVerdict(number, UNCHECKED)
    if check is None:                                                         # no figure, and no checker
        return ClaimVerdict(number, UNCHECKED, [], "verifier")
    if not flagged:
        return ClaimVerdict(number, SUPPORTED, [], "checker")
    if check.verdict == "unsupported" and numeric is not None:               # type: ignore[attr-defined]
        return ClaimVerdict(number, UNSUPPORTED, [CHECKER_ONLY], "checker", detail)
    return ClaimVerdict(number, CHECK, [CHECKER_ONLY], "checker", detail)


def decide(answer: Answer, numeric: list[ClaimNumbers] | None, checked: claim_check.Checked | None) -> Verdict:
    """The answer's verdict from the two checks. Either may be None, when it did not run."""
    if answer.declined or not answer.claims:
        return Verdict(ANSWER_DECLINED)
    checks = checked.checks if checked is not None and checked.checks is not None else None
    claims = [claim_verdict(i, numeric[i - 1] if numeric is not None else None,
                            checks[i - 1] if checks is not None else None)
              for i in range(1, len(answer.claims) + 1)]
    if numeric is None and checks is None:
        return Verdict(ANSWER_UNCHECKED, claims, "neither check could run")
    if any(c.status == UNSUPPORTED for c in claims):
        return Verdict(ANSWER_PARTLY, claims)
    if any(c.status == UNCHECKED for c in claims):
        return Verdict(ANSWER_UNCHECKED, claims, "some claims could not be checked")
    return Verdict(ANSWER_SUPPORTED, claims)


def excerpts_for(connect: Callable | None, answer: Answer, retrieved: list) -> list[numeric_check.Excerpt]:
    """The retrieved passages as the verifier reads them, the cited ones with their stored tables (one query)."""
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
    """Check an answer both ways and decide: the checker's model call runs while the tables are read."""
    if answer.declined or not answer.claims:
        return Verdict(ANSWER_DECLINED), None
    texts = [claim_check.excerpt_of(chunk) for chunk, _score in retrieved]
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(claim_check.check, answer, texts, provider, worked)
        numeric = None
        try:
            numeric = numeric_check.check_answer(answer, excerpts_for(connect, answer, retrieved), worked)
        except Exception:  # noqa: BLE001 - the verdict is an addition; a failed table read must not sink the answer
            log.warning("the numeric check could not run", exc_info=True)
        checked = waiting.result()
    return decide(answer, numeric, checked), checked
