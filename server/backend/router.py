"""Turn an intent into the path the question takes. It decides, and does nothing."""

from dataclasses import dataclass

from backend.intent_classifier import (
    CALCULATION,
    GENERAL,
    Intent,
    UNKNOWN,
)

RETRIEVAL = "retrieval"   # through the documents, answer cited
DECOMPOSE = "decompose"   # split into sub-questions, each in its own filing (6.1); answer cited
DIRECT = "direct"         # straight to the model, no retrieval
CALCULATE = "calculate"   # worked out locally, no model at all
CLARIFY = "clarify"       # nothing sensible to do; ask the user


@dataclass
class Route:
    name: str
    intent: Intent
    reason: str
    downgraded_from: str | None = None


def route(intent: Intent, has_index: bool) -> Route:
    """Pick the path. The model does not know what is indexed, so asking for retrieval against no index is downgraded,
    and the downgrade recorded."""
    if intent.name == CALCULATION:
        return Route(CALCULATE, intent, "arithmetic, worked out locally")

    if intent.name == UNKNOWN:
        return Route(CLARIFY, intent, intent.reason)

    if intent.requires_retrieval:
        if not has_index:
            return Route(
                DIRECT,
                intent,
                "needs documents, but none are indexed - answering unaided",
                downgraded_from=intent.name,
            )
        return Route(RETRIEVAL, intent, "answerable from the indexed documents")

    if intent.name == GENERAL:
        return Route(DIRECT, intent, "general knowledge, no retrieval needed")

    return Route(DIRECT, intent, f"{intent.name} does not need retrieval")


def split(current: Route, why: str) -> Route:
    """A retrieval question that is split into sub-questions: `backend.decompose.wanted` decides, this records it."""
    return Route(DECOMPOSE, current.intent, why)
