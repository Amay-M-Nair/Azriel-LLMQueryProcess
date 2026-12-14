"""Multi-query (ROADMAP 5.2): more ways to search for one question.

A filing rarely words a figure the way a reader asks for it: "revenue" is
"total net sales", "how much was bought back" is "repurchases of common
stock". One query embedded once finds the passages worded like the question,
and misses the rest. So the cheap model writes `config.MULTI_QUERY_COUNT` more
queries (`schemas.SearchQueries`), each kept to the question's company and
periods; `ingestion.pipeline.retrieve` searches every one within the same
filings and fuses the lists with RRF, and the reranker orders the fused list
against the question itself.

Like the other question stages it never takes the question down: a reply that
does not validate, or a call that fails, leaves the question searched alone.
"""

from dataclasses import dataclass, field

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from schemas import SearchQueries
from utils import logs, prompts

log = logs.get(__name__)


@dataclass
class Expansion:
    """The extra search queries (the question itself not among them), and why."""

    queries: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def cost_a_call(self) -> bool:
        """One call the trace has not counted (invalid replies are counted as they happen)."""
        return self.reason == "written by the model"


def distinct(question: str, queries: list[str]) -> list[str]:
    """The queries in order, without repeats and without the question itself (case and spacing ignored)."""
    seen = {" ".join(question.lower().split())}
    out = []
    for q in queries:
        key = " ".join(q.strip().strip('"').lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(q.strip().strip('"'))
    return out


def expand(question: str, provider: Provider | None = None) -> Expansion:
    """More search queries for `question`, if the model can write them."""
    if not question.strip():
        return Expansion([], "the question is empty")
    if provider is None:
        return Expansion([], "no provider to write queries with")

    system, user = prompts.multi_query_prompt(question)
    try:
        reply = provider.for_stage("expand").complete_validated(system, user, SearchQueries)
    except InvalidReply as exc:
        log.info("search queries did not validate: %s", exc)
        return Expansion([], "the queries did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("multi-query unavailable: %s", logs.redact(exc))
        return Expansion([], "multi-query call failed")
    except Exception:  # noqa: BLE001 - never let this sink the question
        log.warning("writing search queries failed", exc_info=True)
        return Expansion([], "multi-query call failed")
    return Expansion(distinct(question, reply.queries), "written by the model")
