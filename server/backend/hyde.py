"""HyDE (ROADMAP 5.3): search with the passage that would answer the question.

A question and the passage answering it are worded differently: one asks "how
much did Apple buy back", the other reports "repurchases of common stock".
HyDE (Gao et al., 2022) has a model write the answering passage and searches
by its meaning instead, since passages lie nearer passages than questions.

The cheap model writes it (`schemas.HypotheticalPassage`) in a filing's style.
A made-up figure would pull the search toward passages holding that figure,
so the prompt asks for placeholders and `scrub` replaces any figure that slips
through. `ingestion.pipeline.retrieve` searches it beside the question: the
passage's vector for the meaning half, the question's words for the keyword
half. The reranker still reads the question.

Never takes the question down: a failed call or an invalid reply leaves the
question searched alone.
"""

import re
from dataclasses import dataclass

from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady
from schemas import HypotheticalPassage
from utils import logs, prompts

log = logs.get(__name__)

#: A figure: a number standing on its own, with any currency sign, separators,
#: decimals or percent sign. Years ("fiscal 2026") are put back by `scrub`; a
#: number joined to letters is a name, not a figure ("Q3", "10-K"), and stays.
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
        return self.reason == "written by the model"


def write(question: str, provider: Provider | None = None) -> Hypothetical:
    """The passage a filing would answer `question` with, figures as placeholders."""
    if not question.strip():
        return Hypothetical(None, "the question is empty")
    if provider is None:
        return Hypothetical(None, "no provider to write with")

    system, user = prompts.hyde_prompt(question)
    try:
        reply = provider.for_stage("hyde").complete_validated(system, user, HypotheticalPassage)
    except InvalidReply as exc:
        log.info("hypothetical passage did not validate: %s", exc)
        return Hypothetical(None, "the passage did not validate")
    except (ProviderNotReady, ProviderError) as exc:
        log.info("HyDE unavailable: %s", logs.redact(exc))
        return Hypothetical(None, "HyDE call failed")
    except Exception:  # noqa: BLE001 - never let this sink the question
        log.warning("writing the hypothetical passage failed", exc_info=True)
        return Hypothetical(None, "HyDE call failed")
    return Hypothetical(scrub(reply.passage), "written by the model")
