"""Turn an intent into the path the question takes. It decides, and does nothing."""

from dataclasses import dataclass

from backend.intent_classifier import CALCULATION, UNKNOWN, Intent

RETRIEVAL = "retrieval"   # through the documents, answer cited
DECOMPOSE = "decompose"   # split into sub-questions, each in its own filing (6.1); answer cited
DIRECT = "direct"         # straight to the model, no retrieval
CALCULATE = "calculate"   # worked out locally, no model at all
CLARIFY = "clarify"       # nothing sensible to do; ask the user


@dataclass
class Route:
    name: str
    downgraded_from: str | None = None


def route(intent: Intent, has_index: bool) -> Route:
    """Pick the path. The model does not know what is indexed, so asking for retrieval against no index is downgraded,
    and the downgrade recorded."""
    if intent.name == CALCULATION:
        return Route(CALCULATE)
    if intent.name == UNKNOWN:
        return Route(CLARIFY)
    if not intent.requires_retrieval:
        return Route(DIRECT)
    return Route(RETRIEVAL) if has_index else Route(DIRECT, downgraded_from=intent.name)
