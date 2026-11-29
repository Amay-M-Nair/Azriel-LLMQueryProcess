"""Work out what kind of question this is.

The order matters more than the cleverness. Most questions are settled by a
rule that costs nothing, and only the genuinely ambiguous ones reach the
model - which is the difference between one API call per question and three,
and on a free tier that is the difference between working all day and being
locked out by lunchtime.

Every path returns an Intent. There is no failure mode where classification
raises and takes the question down with it: a model that is unreachable, or
that replies with something other than JSON, falls back to a route that still
answers.

Built for SEC filings (NEO, the SEC classifier, 2026-11-29). The classifier it
replaced was the old document-chat app's: written for uploaded files, blind to
the conversation, and run at temperature 1.0, it sent complete filing
questions and most follow-ups to "clarify" and routed differently from one run
to the next (2.6). Now:
- a follow-up in a conversation, or a question that names a tracked company,
  is a filing question by rule, at no cost;
- the model sees the earlier questions, and runs at temperature 0;
- with filings indexed, the model's "unknown" still searches: finding nothing
  is recoverable, and a question that was never searched always scores 0.
"""

import json
import re
from dataclasses import dataclass

from backend import calculator
from backend.llm import Provider, ProviderError, ProviderNotReady
from utils import config, logs, prompts

log = logs.get(__name__)

GENERAL = "general"
CALCULATION = "calculation"
DOCUMENT_QUERY = "document_query"
SUMMARIZATION = "summarization"
UNKNOWN = "unknown"

INTENTS = (GENERAL, CALCULATION, DOCUMENT_QUERY, SUMMARIZATION, UNKNOWN)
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
    """What the query is, and how that was decided.

    `method` and `reason` are not decoration - they are what makes a wrong
    route debuggable, and the evaluation harness reports accuracy split by
    method to show whether the heuristics are pulling their weight.
    """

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
    """The tracked company the question names, by ticker or by name, if any.

    Only companies with filings indexed count: naming one that is not would
    send a question to search filings that are not there.
    """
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
        # Retrieval is impossible, so the only question worth asking is
        # whether the model can answer unaided - and it may as well try.
        return _intent(GENERAL, "heuristic", "no documents are indexed")

    from backend.query_rewriter import needs_rewriting

    if needs_rewriting(query, history or []):
        # Every turn of this system is about the filings, so a question that
        # leans on the one before is too. The rewriter makes it standalone.
        return _intent(DOCUMENT_QUERY, "heuristic", "a follow-up in the conversation")

    company = names_a_company(query, sources)
    if company:
        return _intent(DOCUMENT_QUERY, "heuristic", f"names a tracked company ({company})")

    return None


def parse_reply(reply: str) -> tuple[str, bool] | None:
    """Pull (intent, requires_retrieval) out of the model's reply.

    Models wrap JSON in code fences, prefix it with "Here you go:", or return
    the right object inside a larger one. Finding the first balanced object
    and reading it is more forgiving than json.loads on the whole string, and
    costs nothing when the reply was clean to begin with.
    """
    if not reply:
        return None

    candidate = reply.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()

    match = re.search(r"\{.*?\}", candidate, re.DOTALL)
    if not match:
        return None

    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    name = str(payload.get("intent", "")).strip().lower()
    if name not in INTENTS:
        return None

    retrieval = payload.get("requires_retrieval")
    if not isinstance(retrieval, bool):
        # The model named an intent but garbled the flag; the intent is the
        # part that took judgement, so keep it and derive the rest.
        retrieval = name in NEEDS_RETRIEVAL

    return name, retrieval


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
        reply = provider.for_stage("classify").complete(system, user)
    except (ProviderNotReady, ProviderError) as exc:
        # Redacted here, not only when logged: this reason is also shown in
        # the debug panel, and a client that puts the key in the request URL
        # puts it in the error it raises.
        return _fallback(has_index, f"classifier call failed: {logs.redact(exc)}")
    except Exception as exc:  # noqa: BLE001 - never let this sink the question
        return _fallback(has_index, f"classifier call failed: {logs.redact(exc)}")

    parsed = parse_reply(reply)
    if parsed is None:
        return _fallback(has_index, "classifier did not return usable JSON")

    name, retrieval = parsed
    if name == UNKNOWN and has_index:
        # The rules already caught the empty query, so this has words in it.
        # Searching and finding nothing is recoverable (the answer says the
        # filings do not say); refusing to search never is.
        return _intent(DOCUMENT_QUERY, "llm", "the model could not place it; searched anyway")
    if retrieval and not has_index:
        # The model cannot know what is indexed better than we do.
        return _intent(name, "llm", "model chose retrieval, but nothing is indexed",
                       requires_retrieval=False)

    return _intent(name, "llm", "classified by the model", requires_retrieval=retrieval)


def _fallback(has_index: bool, reason: str) -> Intent:
    """Where a question goes when classification could not be done.

    With documents indexed the safe default is to retrieve: an answer grounded
    in the user's files and cited is recoverable if the routing was wrong,
    whereas answering from memory when the files held the answer looks
    authoritative and is not.
    """
    log.info("classification fell back: %s", reason)
    if has_index:
        return _intent(DOCUMENT_QUERY, "fallback", reason)
    return _intent(GENERAL, "fallback", reason)
