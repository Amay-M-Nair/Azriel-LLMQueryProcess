"""The answer, from the excerpts (every claim cites one) or, for a general question, from the model alone."""

from backend import filters, refusal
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
    """The excerpts as a numbered list the model can cite, with the conversation above them when there is one: without
    it "where does that figure come from?" is a non-sequitur to the model writing the answer."""
    blocks = [(index, chunk.label, chunk.text) for index, (chunk, _score) in enumerate(retrieved, start=1)]
    excerpts = prompts.spotlit(blocks, also=question) if blocks else "(no excerpts were retrieved)"

    preamble = ""
    if history:
        conversation = prompts.history_block(history, config.HISTORY_TURNS)
        preamble = f"Conversation so far:\n{conversation}\n\n---\n\n"

    calculated = f"---\n\n{worked}\n\n" if worked else ""
    reports = {chunk.accession for chunk, _score in retrieved}
    outlook = prompts.NEWEST_OUTLOOK if len(reports) > 1 and filters.looks_ahead(question) else ""
    return (
        f"{preamble}Here are the source excerpts:\n\n{excerpts}\n\n"
        f"{calculated}---\n\nQuestion: {question}{outlook}{prompts.answer_check() if blocks else ''}"
    )


def answer(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    provider: Provider | None = None,
    length: str = prompts.DEFAULT_LENGTH,
    history: list[dict] | None = None,
    worked: str | None = None,
    figures: list | None = None,
) -> Answer:
    """Answer from the excerpts: every claim cites one of them, or the answer declines.

    `worked` is what the calculator worked out on the split route, for the model to state rather than compute. `figures`
    (`decompose.required`) are those it must then state: a reply that leaves one out is shown back once, and the reply
    stating more of them is kept. Raises InvalidReply when no reply validated.
    """
    from backend import decompose

    provider = (provider or get_provider()).for_stage("answer")
    system, prompt = prompts.rag_system(length), build_prompt(question, retrieved, history, worked)
    reply = provider.complete_validated(system, prompt, Answer, sources=len(retrieved))
    if missing := decompose.unstated(reply, figures or []):
        problems = prompts.WORKED_RETRY.format(figures="; ".join(w for w, _ in figures), missing="; ".join(missing))
        # Counted like a reply that did not validate: a call the stage did not plan.
        provider._report_invalid({"schema": "Answer", "attempt": 1, "retried": True,
                                  "error": f"worked figures not stated: {'; '.join(missing)}"})
        try:
            again = provider.complete_validated(system, prompts.retry_prompt(prompt, reply.model_dump_json(),
                                                                             problems),
                                                Answer, sources=len(retrieved))
            if len(decompose.unstated(again, figures)) < len(missing):
                reply = again
        except InvalidReply:
            pass                                   # the first reply stands
    return reply.model_copy(update={"decline_reason": refusal.worded(reply.decline_reason)})


def direct_answer(
    question: str,
    history: list[dict] | None = None,
    provider: Provider | None = None,
    length: str = prompts.DEFAULT_LENGTH,
) -> Answer:
    """Answer from the model's own knowledge: claims with no citations."""
    provider = (provider or get_provider()).for_stage("answer")
    system, user = prompts.direct_prompt(
        question, history or [], config.HISTORY_TURNS, length
    )
    return provider.complete_validated(system, user, Answer, sources=0)
