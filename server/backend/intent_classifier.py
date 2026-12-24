"""Work out what kind of question this is.

A follow-up in a conversation, or a question naming a tracked company, is a filing question by rule, at no cost. With
filings indexed, the model's "unknown" still searches: finding nothing is recoverable, never searching is not.
"""

import re
from dataclasses import dataclass

from backend import calculator
from backend.llm import InvalidReply, Provider
from schemas import IntentResult
from utils import config, logs, prompts

log = logs.get(__name__)

GENERAL = "general"
CALCULATION = "calculation"
DOCUMENT_QUERY = "document_query"
SUMMARIZATION = "summarization"
UNKNOWN = "unknown"

NEEDS_RETRIEVAL = {DOCUMENT_QUERY, SUMMARIZATION}

SUMMARY_PATTERN = re.compile(
    r"^\s*(?:please\s+)?(?:can you\s+)?"
    r"(?:summari[sz]e|summari[sz]ation|tl;?dr|give me (?:a |an )?(?:summary|overview)|"
    r"what(?:'s| is) this (?:document|file|pdf) about|what do(?:es)? (?:this|these) "
    r"(?:document|file|pdf)s? (?:say|cover)|outline)\b",
    re.IGNORECASE,
)


@dataclass
class Intent:
    """What the query is, and how that was decided, which is what makes a wrong route debuggable."""

    name: str
    requires_retrieval: bool
    method: str   # heuristic | llm | fallback
    reason: str

    @property
    def from_model(self) -> bool:
        return self.method == "llm"


def _intent(name: str, method: str, reason: str, requires_retrieval=None) -> Intent:
    if requires_retrieval is None:
        requires_retrieval = name in NEEDS_RETRIEVAL
    return Intent(name, requires_retrieval, method, reason)


def names_a_company(query: str, sources: list[str] | None) -> str | None:
    """The tracked company the question names, by ticker or by name, if any filing of it is indexed."""
    indexed = {s.split()[0] for s in sources or [] if s.split()}
    for ticker, names in config.COMPANY_NAMES.items():
        if ticker not in indexed:
            continue
        if re.search(rf"\b{re.escape(ticker)}\b", query):
            return ticker
        if any(re.search(rf"(?<![\w&]){re.escape(name)}(?![\w&])", query, re.IGNORECASE) for name in names):
            return ticker
    return None


def classify_by_rule(query: str, has_index: bool, sources: list[str] | None = None,
                     history: list[dict] | None = None) -> Intent | None:
    """The free pass. None means this one needs the model."""
    if not query.strip():
        return _intent(UNKNOWN, "heuristic", "the query is empty")

    if calculator.looks_arithmetic(query):
        return _intent(CALCULATION, "heuristic", "parses as an arithmetic expression")

    if SUMMARY_PATTERN.match(query):
        if not has_index:
            return _intent(
                UNKNOWN, "heuristic", "asks for a summary, but nothing is indexed"
            )
        return _intent(SUMMARIZATION, "heuristic", "asks for a summary")

    if not has_index:
        return _intent(GENERAL, "heuristic", "no documents are indexed")

    from backend.query_rewriter import needs_rewriting

    if needs_rewriting(query, history or []):
        # Every turn is about the filings, so a question that leans on the one before is too.
        return _intent(DOCUMENT_QUERY, "heuristic", "a follow-up in the conversation")

    company = names_a_company(query, sources)
    if company:
        return _intent(DOCUMENT_QUERY, "heuristic", f"names a tracked company ({company})")

    return None


def classify(
    query: str,
    has_index: bool,
    sources: list[str] | None = None,
    provider: Provider | None = None,
    history: list[dict] | None = None,
) -> Intent:
    """Name the intent, using the model only when the rules cannot decide."""
    ruled = classify_by_rule(query, has_index, sources, history)
    if ruled is not None:
        return ruled

    if provider is None:
        return _fallback(has_index, "no provider available to classify with")

    system, user = prompts.intent_prompt(query, sources or [], history)
    try:
        reply = provider.for_stage("classify").complete_validated(system, user, IntentResult)
    except InvalidReply as exc:            # not "call failed": the model answered, so it is not asked again
        return _fallback(has_index, f"classifier reply did not validate: {exc}")
    except Exception as exc:               # redacted: the reason is shown in the trace panel, not only logged
        return _fallback(has_index, f"classifier call failed: {logs.redact(exc)}")

    name, retrieval = reply.intent, reply.requires_retrieval
    if name == UNKNOWN and has_index:
        return _intent(DOCUMENT_QUERY, "llm", "the model could not place it; searched anyway")
    if retrieval and not has_index:
        return _intent(name, "llm", "model chose retrieval, but nothing is indexed",
                       requires_retrieval=False)

    return _intent(name, "llm", "classified by the model", requires_retrieval=retrieval)


def _fallback(has_index: bool, reason: str) -> Intent:
    """Where a question goes when classification could not be done."""
    log.info("classification fell back: %s", reason)
    if has_index:
        return _intent(DOCUMENT_QUERY, "fallback", reason)
    return _intent(GENERAL, "fallback", reason)
