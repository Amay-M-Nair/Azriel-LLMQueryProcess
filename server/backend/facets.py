"""Read what a filing question is about: companies, fiscal periods, the figure.

"What was Apple's net income for fiscal 2026?" is about AAPL, fiscal 2026, the
whole year, net income. ROADMAP 4.3 filters the search on exactly that, so a
question about fiscal 2026 stops retrieving fiscal 2025's excerpts. This reads
it, as a validated `schemas.QueryFacets`, from the standalone question (after
the rewrite), on the cheap model at temperature 0.

Built after 3.3 at the owner's request (NEO), ahead of 4.3. For now the facets
are only recorded, on the trace and in the evaluation's answer records, where
they are scored against the golden set's `about`. Nothing is filtered on them
until 4.3, so they cannot change an answer yet.

Like classifying and rewriting, it never takes the question down: a reply
that does not validate, or a call that fails, leaves the facets unknown.
"""

from dataclasses import dataclass

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from schemas import QueryFacets
from utils import logs, prompts

log = logs.get(__name__)


@dataclass
class Facets:
    """The facets read, or None, and why."""

    result: QueryFacets | None
    reason: str

    @property
    def cost_a_call(self) -> bool:
        """One call the trace has not counted. Replies that did not validate
        are counted as they happen (`QueryTrace.record_invalid`)."""
        return self.reason == "read by the model"


def extract(question: str, provider: Provider | None = None) -> Facets:
    """The companies, periods and figure `question` asks about, if the model can say."""
    if not question.strip():
        return Facets(None, "the question is empty")
    if provider is None:
        return Facets(None, "no provider to read facets with")

    system, user = prompts.facets_prompt(question)
    try:
        reply = provider.for_stage("facets").complete_validated(system, user, QueryFacets)
    except InvalidReply as exc:
        # Not "call failed": the model answered, twice, and is counted, not retried.
        log.info("facets did not validate: %s", exc)
        return Facets(None, "the facets did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("facets unavailable: %s", logs.redact(exc))
        return Facets(None, "facets call failed")
    except Exception:  # noqa: BLE001 - never let this sink the question
        log.warning("reading facets failed", exc_info=True)
        return Facets(None, "facets call failed")
    return Facets(reply, "read by the model")
