"""HyDE (ROADMAP 5.3): search with the passage that would answer the question."""

import re
from dataclasses import dataclass

from backend.llm import Provider, attempt
from schemas import HypotheticalPassage
from utils import prompts

WRITTEN = "written by the model"
#: A number standing on its own, with any currency or percent sign. One joined to letters is a name ("Q3", "10-K").
FIGURE = re.compile(r"(?<![\w.$-])\$?\d[\d,]*(?:\.\d+)?%?(?![\w-])")


def scrub(text: str) -> str:
    """`text` with every figure but a year replaced by X."""
    def placeholder(m: re.Match) -> str:
        token = m.group(0)
        if re.fullmatch(r"(19|20)\d\d", token):
            return token
        return "$X" if token.startswith("$") else "X%" if token.endswith("%") else "X"
    return FIGURE.sub(placeholder, text)


@dataclass
class Hypothetical:
    """The passage written, or None, and why."""

    passage: str | None
    reason: str

    @property
    def cost_a_call(self) -> bool:
        return self.reason == WRITTEN


def write(question: str, provider: Provider | None = None) -> Hypothetical:
    """The passage a filing would answer `question` with, figures as placeholders."""
    if not question.strip():
        return Hypothetical(None, "the question is empty")
    if provider is None:
        return Hypothetical(None, "no provider to write with")

    system, user = prompts.hyde_prompt(question)
    reply, why = attempt(lambda: provider.for_stage("hyde").complete_validated(system, user, HypotheticalPassage),
                         "the passage", "HyDE call")
    return Hypothetical(scrub(reply.passage) if reply else None, why or WRITTEN)
