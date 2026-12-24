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
    """The query to search with, and whether it was changed at all."""

    query: str
    original: str
    changed: bool
    reason: str

    @property
    def cost_a_call(self) -> bool:
        return self.reason == "rewritten by the model"


def needs_rewriting(query: str, history: list[dict]) -> bool:
    """Cheap test for whether this question leans on the conversation."""
    if not history or not query.strip():
        return False
    if DANGLING_REFERENCE.search(query):
        return True
    if CONTINUATION.match(query):
        return True
    return len(query.split()) <= config.SHORT_FOLLOWUP_WORDS


def looks_degenerate(rewritten: str, original: str) -> bool:
    """Not a rewrite: models asked for one sometimes answer, return the prompt, or explain themselves."""
    if not rewritten:
        return True
    if len(rewritten) > max(len(original) * 4, 200):
        return True
    if "\n" in rewritten.strip():
        return True
    return False


def rewrite(
    query: str,
    history: list[dict],
    provider: Provider | None = None,
) -> Rewrite:
    """Resolve references in `query`, or hand it back untouched."""
    original = query

    if not needs_rewriting(query, history):
        return Rewrite(query, original, False, "stands on its own")

    if provider is None:
        return Rewrite(query, original, False, "no provider to rewrite with")

    system, user = prompts.rewrite_prompt(query, history, config.HISTORY_TURNS)
    reply, why = attempt(lambda: provider.for_stage("rewrite").complete_validated(system, user, RewriteResult),
                         "the rewrite", "rewrite call")
    if reply is None:
        return Rewrite(query, original, False, why)

    # A model sometimes quotes the question it rewrote.
    cleaned = reply.question.strip('"').strip("'").strip()
    if looks_degenerate(cleaned, original):
        log.info("discarded an unusable rewrite (%d chars)", len(cleaned))
        return Rewrite(query, original, False, "the rewrite was unusable")

    if cleaned.lower() == original.strip().lower():
        return Rewrite(original, original, False, "the model left it unchanged")

    return Rewrite(cleaned, original, True, "rewritten by the model")
