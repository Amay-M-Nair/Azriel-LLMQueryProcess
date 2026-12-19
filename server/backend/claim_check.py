"""Check each claim of an answer against the excerpts it cites (ROADMAP 7.2).

After the answer is written, one gpt-oss-20b call reads every claim beside the
excerpts that claim cites and says whether they support it: supported, partly,
or unsupported (NEO R8: one call per answer, not one per claim). 7.1 made each
claim one fact, so a verdict is about one thing.

Like facets, the check never takes the question down. A call that fails, or a
reply that does not validate, leaves the answer unchecked, and says why: an
unchecked answer is not a supported one.

In production this is what 7.4's verdict reads. The fp32 NLI model that
`evaluation.claim_check` runs beside it offline does not run here (0.7: it
does not fit the instance).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from schemas import SUPPORTS, Answer, ClaimCheck, ClaimChecks
from utils import logs, prompts

log = logs.get(__name__)

#: One excerpt as the checker reads it: (label, text).
Excerpt = tuple[str, str]


def label(ticker: str, form: str, fiscal_year: int, fiscal_period: str, section: str = "") -> str:
    """The line that names a passage's filing, as the reranker's header does (5.1)."""
    period = "full year" if fiscal_period == "FY" else fiscal_period
    where = f" | {section}" if section else ""
    return f"{ticker} {form}, fiscal {fiscal_year} {period}{where}"


def excerpt_of(chunk) -> Excerpt:
    """A retrieved chunk as an excerpt."""
    return label(chunk.ticker, chunk.form, chunk.fiscal_year, chunk.fiscal_period, chunk.section), chunk.text


@dataclass
class Checked:
    """The checks of one answer, or why there are none."""

    checks: list[ClaimCheck] | None
    reason: str
    # A call the trace has not counted: replies that did not validate are counted as they happen.
    model_calls: int = 0
    verdicts: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.verdicts = [c.verdict for c in self.checks or []]

    @property
    def checked(self) -> bool:
        return self.checks is not None

    @property
    def counts(self) -> dict[str, int]:
        return {v: self.verdicts.count(v) for v in SUPPORTS}

    @property
    def flagged(self) -> list[int]:
        """The claims (from 1) that are not fully supported."""
        return [c.claim for c in self.checks or [] if c.verdict != "supported"]


def request(answer: Answer, excerpts: list[Excerpt], worked: tuple[str, ...] | list[str] = ()) -> tuple[str, str] | None:
    """The (system, user) prompt for `answer`, or None when there is nothing to check.

    `excerpts` is numbered from 1 as the answer's citations are. A citation past
    the end of it is dropped from the list shown (the answer's own validation
    already refuses one).
    """
    if answer.declined or not answer.claims:
        return None
    cited = {n: excerpts[n - 1] for n in answer.cited if 1 <= n <= len(excerpts)}
    claims = [(c.text, [n for n in c.citations if n in cited]) for c in answer.claims]
    return prompts.claim_check_prompt(claims, cited, worked)


def check(answer: Answer, excerpts: list[Excerpt], provider: Provider | None,
          worked: tuple[str, ...] | list[str] = ()) -> Checked:
    """Each claim of `answer` checked against its citations, if the model can say.

    `worked` is the calculator's lines on the split route (6.1): a Q4 figure is the year less nine months,
    which no single excerpt states, so the checker is told what the calculator did and checks its inputs.
    """
    asked = request(answer, excerpts, worked)
    if asked is None:
        return Checked([], "nothing to check")
    if provider is None:
        return Checked(None, "no provider to check with")
    system, user = asked
    try:
        reply = provider.for_stage("check").complete_validated(
            system, user, ClaimChecks, sources=len(answer.claims))
    except InvalidReply as exc:
        log.info("the claim check did not validate: %s", exc)
        return Checked(None, "the claim check did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("claim check unavailable: %s", logs.redact(exc))
        return Checked(None, "the claim check call failed")
    except Exception:  # noqa: BLE001 - never let this sink the question
        log.warning("checking claims failed", exc_info=True)
        return Checked(None, "the claim check call failed")
    return Checked(reply.checks, "checked by the model", model_calls=1)
