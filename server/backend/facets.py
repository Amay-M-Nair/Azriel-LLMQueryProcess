"""Read what a filing question is about: companies, fiscal periods, the figure."""

import re
from dataclasses import dataclass

from backend.llm import Provider, attempt
from schemas import QueryFacets
from utils import config, prompts


@dataclass
class Facets:
    """The facets read, or None, and why."""

    result: QueryFacets | None
    reason: str


def companies_in(text: str) -> list[str]:
    """The tracked companies a text names, by any of their names ("J&J", "Johnson & Johnson")."""
    return [ticker for ticker, names in config.COMPANY_NAMES.items()
            if any(re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) for name in names)]


def extract(question: str, provider: Provider | None = None) -> Facets:
    """The companies, periods and figure `question` asks about, if the model can say."""
    if not question.strip():
        return Facets(None, "the question is empty")
    if provider is None:
        return Facets(None, "no provider to read facets with")

    system, user = prompts.facets_prompt(question)
    reply, why = attempt(lambda: provider.for_stage("facets").complete_validated(system, user, QueryFacets),
                         "the facets", "facets call")
    return Facets(reply, why or "read by the model")
