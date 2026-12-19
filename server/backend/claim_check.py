"""Each claim of an answer, read against the excerpts it cites by a model (ROADMAP 7.2).

One gpt-oss-20b call per answer (NEO R8, the `check` stage: low effort, temperature 0)
reads every claim beside the excerpts it cites, with the calculator's lines on the split
route (6.1), and says of each: supported, partly, or unsupported, with a reason.

What it is good for, as measured (NEO 7.2): it reads claims that have no figure, which
the numeric verifier (7.3) cannot, and it notices a claim about the wrong company or
measure. What it is not good for: when it disagrees with the verifier about a claim's
figures it is wrong about as often as right, it does not give the same verdict twice
about a borderline claim, and its reasons are sometimes invented. So the verdict (7.4)
uses it as the verifier's partner, and never shows its reason as fact.

It never takes the question down: a failed call or a reply that does not validate
leaves the answer unchecked (`Checked.checks` is None), which is not the same as
supported.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from schemas import SUPPORTS, Answer, ClaimCheck, ClaimChecks
from utils import logs, prompts

log = logs.get(__name__)

#: One excerpt as the checker reads it: (label, text).
Excerpt = tuple[str, str]


def label(ticker: str, form: str, fiscal_year: int, fiscal_period: str, section: str = "") -> str:
    """The line naming a passage's filing, as the reranker's header names it (5.1): "AAPL 10-K, fiscal 2026
    full year | MD&A"."""
    period = "full year" if fiscal_period == "FY" else fiscal_period
    return f"{ticker} {form}, fiscal {fiscal_year} {period}" + (f" | {section}" if section else "")


def excerpt_of(chunk) -> Excerpt:
    return label(chunk.ticker, chunk.form, chunk.fiscal_year, chunk.fiscal_period, chunk.section), chunk.text


@dataclass
class Checked:
    """The checks of one answer, one per claim in order; None when it could not be checked, and why."""

    checks: list[ClaimCheck] | None
    reason: str
    model_calls: int = 0         # a call the trace has not counted (a reply that did not validate is counted as it happens)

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
    """The checker's (system, user) prompt: each claim with the excerpts it cites, numbered as the answer cites
    them (`excerpts` from 1). A citation past the end of `excerpts` is left out."""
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
    try:
        reply = provider.for_stage("check").complete_validated(system, user, ClaimChecks, sources=len(answer.claims))
    except InvalidReply as exc:
        log.info("the claim check did not validate: %s", exc)
        return Checked(None, "the claim check did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("claim check unavailable: %s", logs.redact(exc))
        return Checked(None, "the claim check call failed")
    except Exception:  # noqa: BLE001 - never let the check take the question down
        log.warning("checking claims failed", exc_info=True)
        return Checked(None, "the claim check call failed")
    return Checked(reply.checks, "checked by the model", model_calls=1)
