"""Each claim of an answer, read against the excerpts it cites by one gpt-oss-20b call (ROADMAP 7.2).

It reads claims with no figure, which the numeric verifier cannot, and notices a wrong company or measure. About figures
it is wrong as often as right where the two disagree, and its reasons are sometimes invented: so the verdict (7.4) uses
it as the verifier's partner, and never shows its reason as fact.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.llm import Provider, attempt
from schemas import SUPPORTS, Answer, ClaimCheck, ClaimChecks
from utils import prompts

#: One excerpt as the checker reads it: (label, text).
Excerpt = tuple[str, str]


def label(ticker: str, form: str, fiscal_year: int, fiscal_period: str, section: str = "") -> str:
    """The line naming a passage's filing: "AAPL 10-K, fiscal 2026 full year | MD&A"."""
    period = "full year" if fiscal_period == "FY" else fiscal_period
    return f"{ticker} {form}, fiscal {fiscal_year} {period}" + (f" | {section}" if section else "")


def excerpt_of(chunk) -> Excerpt:
    return label(chunk.ticker, chunk.form, chunk.fiscal_year, chunk.fiscal_period, chunk.section), chunk.text


@dataclass
class Checked:
    """The checks of one answer, one per claim in order; None when it could not be checked, and why."""

    checks: list[ClaimCheck] | None
    reason: str
    model_calls: int = 0         # calls the trace has not counted; an invalid reply is counted as it happens

    @property
    def checked(self) -> bool:
        return self.checks is not None

    @property
    def verdicts(self) -> list[str]:
        return [c.verdict for c in self.checks or []]

    @property
    def counts(self) -> dict[str, int]:
        return {v: self.verdicts.count(v) for v in SUPPORTS}

    @property
    def flagged(self) -> list[int]:
        """The claims (from 1) it did not find fully supported."""
        return [c.claim for c in self.checks or [] if c.verdict != "supported"]


def request(answer: Answer, excerpts: list[Excerpt], worked: list[str] | tuple[str, ...] = ()) -> tuple[str, str]:
    """The checker's (system, user) prompt: each claim with the excerpts it cites, numbered as the answer cites them."""
    cited = {n: excerpts[n - 1] for n in answer.cited if 1 <= n <= len(excerpts)}
    claims = [(c.text, [n for n in c.citations if n in cited]) for c in answer.claims]
    return prompts.claim_check_prompt(claims, cited, worked)


def check(answer: Answer, excerpts: list[Excerpt], provider: Provider | None,
          worked: list[str] | tuple[str, ...] = ()) -> Checked:
    """Each claim of `answer` checked against what it cites, if the model can say."""
    if answer.declined or not answer.claims:
        return Checked([], "nothing to check")
    if provider is None:
        return Checked(None, "no provider to check with")
    system, user = request(answer, excerpts, worked)
    reply, why = attempt(lambda: provider.for_stage("check").complete_validated(system, user, ClaimChecks,
                                                                                sources=len(answer.claims)),
                         "the claim check", "the claim check call")
    return Checked(None, why) if reply is None else Checked(reply.checks, "checked by the model", model_calls=1)
