"""Generating an answer - with retrieved excerpts, or without.

Two prompts, two contracts. A retrieval answer is bound to the excerpts and
must cite them; a direct answer has nothing to cite and must not pretend
otherwise. Keeping them apart is what stops a general question picking up
citation machinery that has nothing behind it.

Both come back as a `schemas.Answer` (ROADMAP 3.3): claims, each with the
excerpts it rests on, or a decline. The schema holds the contract the prompts
state - a retrieval answer's claims each cite one of its excerpts, a direct
answer's cite none - and a reply that breaks it is shown back to the model
once before the answer fails.

Nothing here decides *which* path a question takes - that is the router's
job - and nothing here touches Streamlit.
"""

from backend import refusal
from backend.llm import InvalidReply, Provider, ProviderError, ProviderNotReady, get_provider
from ingestion.chunker import Chunk
from schemas import Answer
from utils import config, prompts

__all__ = [
    "InvalidReply",
    "ProviderError",
    "ProviderNotReady",
    "answer",
    "build_prompt",
    "direct_answer",
]


def build_prompt(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    history: list[dict] | None = None,
    worked: str | None = None,
) -> str:
    """Lay the excerpts out as a numbered list the model can cite by number.

    The conversation goes above them when there is one. Rewriting solves a
    different problem: it fixes what gets searched for, so "where does that
    figure come from?" retrieves the right excerpts and still reads as a
    non-sequitur, because the model writing the answer never saw what it was
    being asked about.

    It is kept in its own block, and the system prompt says plainly that it is
    not evidence. Given a conversation and sources run together, a model will
    cite the conversation.
    """
    blocks = []
    for index, (chunk, _score) in enumerate(retrieved, start=1):
        blocks.append(f"[{index}] Source: {chunk.label}\n{chunk.text}")

    excerpts = "\n\n".join(blocks) if blocks else "(no excerpts were retrieved)"

    preamble = ""
    if history:
        conversation = prompts.history_block(history, config.HISTORY_TURNS)
        preamble = f"Conversation so far:\n{conversation}\n\n---\n\n"

    # What the calculator worked out on the split route (6.1), after the excerpts it cites.
    calculated = f"---\n\n{worked}\n\n" if worked else ""
    return (
        f"{preamble}Here are the source excerpts:\n\n{excerpts}\n\n"
        f"{calculated}---\n\nQuestion: {question}"
    )


def answer(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    provider: Provider | None = None,
    length: str = prompts.DEFAULT_LENGTH,
    history: list[dict] | None = None,
    worked: str | None = None,
) -> Answer:
    """Answer from the excerpts: every claim cites one of them, or the answer declines.

    `worked` is what the calculator worked out on the split route (6.1), given
    beside the excerpts for the model to state rather than compute.

    Raises InvalidReply if no reply validated, even when asked again.
    """
    provider = (provider or get_provider()).for_stage("answer")
    reply = provider.complete_validated(
        prompts.rag_system(length), build_prompt(question, retrieved, history, worked),
        Answer, sources=len(retrieved),
    )
    # Every gap or decline opens "The filing does not say" (5.4), whatever the model wrote.
    return reply.model_copy(update={"decline_reason": refusal.worded(reply.decline_reason)})


def direct_answer(
    question: str,
    history: list[dict] | None = None,
    provider: Provider | None = None,
    length: str = prompts.DEFAULT_LENGTH,
) -> Answer:
    """Answer from the model's own knowledge: claims with no citations.

    History goes in so a conversation stays coherent across turns - without
    it, "and why is that?" has nothing to attach to.
    """
    provider = (provider or get_provider()).for_stage("answer")
    system, user = prompts.direct_prompt(
        question, history or [], config.HISTORY_TURNS, length
    )
    return provider.complete_validated(system, user, Answer, sources=0)
