"""Make a follow-up question stand on its own."""

import re
from dataclasses import dataclass

from backend.llm import Provider, attempt
from schemas import RewriteResult
from utils import config, logs, prompts

log = logs.get(__name__)

# Words that point at something said earlier rather than naming it.
DANGLING_REFERENCE = re.compile(
    r"\b(it|its|it's|that|this|these|those|they|them|their|"
    r"the former|the latter|the above|the same)\b",
    re.IGNORECASE,
)

# Openers that are almost always continuations.
CONTINUATION = re.compile(
    r"^\s*(and|but|so|also|what about|how about|why not|why|what else|"
    r"anything else|more|go on|continue|elaborate|expand)\b",
    re.IGNORECASE,
)


@dataclass
class Rewrite:
    """The query to search with, and how it came to be."""

    query: str
    reason: str


def needs_rewriting(query: str, history: list[dict]) -> bool:
    """Cheap test for whether this question leans on the conversation."""
    if not history or not query.strip():
        return False
    return bool(DANGLING_REFERENCE.search(query) or CONTINUATION.match(query)
                or len(query.split()) <= config.SHORT_FOLLOWUP_WORDS)


def looks_degenerate(rewritten: str, original: str) -> bool:
    """Not a rewrite: models asked for one sometimes answer, return the prompt, or explain themselves."""
    return not rewritten or len(rewritten) > max(len(original) * 4, 200) or "\n" in rewritten.strip()


def rewrite(query: str, history: list[dict], provider: Provider | None = None) -> Rewrite:
    """Resolve references in `query`, or hand it back untouched."""
    if not needs_rewriting(query, history):
        return Rewrite(query, "stands on its own")
    if provider is None:
        return Rewrite(query, "no provider to rewrite with")

    system, user = prompts.rewrite_prompt(query, history)
    reply, why = attempt(lambda: provider.for_stage("rewrite").complete_validated(system, user, RewriteResult),
                         "the rewrite", "rewrite call")
    if reply is None:
        return Rewrite(query, why)

    # A model sometimes quotes the question it rewrote.
    cleaned = reply.question.strip('"').strip("'").strip()
    if looks_degenerate(cleaned, query):
        log.info("discarded an unusable rewrite (%d chars)", len(cleaned))
        return Rewrite(query, "the rewrite was unusable")
    if cleaned.lower() == query.strip().lower():
        return Rewrite(query, "the model left it unchanged")
    return Rewrite(cleaned, "rewritten by the model")
