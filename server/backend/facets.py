"""Read what a filing question is about: companies, fiscal periods, the figure."""

from dataclasses import dataclass

from backend.llm import Provider, attempt
from schemas import QueryFacets
from utils import prompts

READ = "read by the model"


@dataclass
class Facets:
    """The facets read, or None, and why."""

    result: QueryFacets | None
    reason: str

    @property
    def cost_a_call(self) -> bool:
        """A call the trace has not counted; an invalid reply is counted as it happens."""
        return self.reason == READ


def extract(question: str, provider: Provider | None = None) -> Facets:
    """The companies, periods and figure `question` asks about, if the model can say."""
    if not question.strip():
        return Facets(None, "the question is empty")
    if provider is None:
        return Facets(None, "no provider to read facets with")

    system, user = prompts.facets_prompt(question)
    reply, why = attempt(lambda: provider.for_stage("facets").complete_validated(system, user, QueryFacets),
                         "the facets", "facets call")
    return Facets(reply, why or READ)
