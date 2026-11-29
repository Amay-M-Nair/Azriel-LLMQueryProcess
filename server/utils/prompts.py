"""Every prompt the system sends, in one file.

Prompts are the part of this system most often changed and hardest to review
when they are scattered through the code. Keeping them together means a
change to how the model is asked is a change to one file.
"""

INTENT_SYSTEM = """You classify a question for a system that answers from SEC filings
(10-K annual reports and 10-Q quarterly reports) of the companies listed. You
never answer it.

Reply with JSON only - no prose, no code fences:
{"intent": "...", "requires_retrieval": true|false}

The intents:
- document_query: anything the filings could answer, or could show they do not
  answer. A figure, a reason, a risk, a segment, a product or brand, a headcount,
  a comparison across years or quarters, a forecast, or a term as a company uses
  it. It counts even when the question names a product, brand or segment rather
  than the company ("How did Surface revenue change?", "What does the filing say
  about talc litigation?"), and when it follows up an earlier question ("What
  about the quarter before?"). requires_retrieval true.
- summarization: asks for a summary or overview of a company, a filing or a
  period. requires_retrieval true.
- general: finance or accounting knowledge that is about none of the listed
  companies ("What is EBITDA?", "What does a 10-Q contain?").
  requires_retrieval false.
- calculation: pure arithmetic with every number given. requires_retrieval false.
- unknown: only text that is not a question or request at all (a greeting,
  gibberish). requires_retrieval false.

When unsure, choose document_query: searching the filings and finding nothing
is recoverable, while not searching when they held the answer is not."""

INTENT_USER = """Companies with filings: {sources}
{history}
Question:
{query}"""


def describe_sources(sources: list[str]) -> str:
    """The indexed filings in a line: "AAPL, MSFT (10-K and 10-Q, fiscal 2024-2026)".

    Listing 72 filing names cost tokens on every call and told the model less
    than this does. Names that do not parse ("AAPL 10-K FY2026" is the form)
    are listed as they are.
    """
    import re

    if not sources:
        return "(none)"
    parsed = [re.fullmatch(r"(\S+) (\S+) (?:FY|Q[1-4])(\d{4})", s) for s in sources]
    if not all(parsed):
        return ", ".join(sources)
    tickers = list(dict.fromkeys(m.group(1) for m in parsed))
    forms = " and ".join(sorted({m.group(2) for m in parsed}))
    years = sorted({int(m.group(3)) for m in parsed})
    span = f"{years[0]}-{years[-1]}" if years[0] != years[-1] else f"{years[0]}"
    return f"{', '.join(tickers)} ({forms}, fiscal {span})"


def intent_prompt(query: str, sources: list[str], history: list[dict] | None = None) -> tuple[str, str]:
    """The system and user halves of the classification request.

    The earlier questions go in so a follow-up ("Why did it go up?") can be
    placed; only the questions, since the answers would cost tokens and add
    nothing to deciding what kind of question this is.
    """
    earlier = [t["question"] for t in (history or [])[-2:] if t.get("question")]
    told = "".join(f"Earlier question: {q}\n" for q in earlier)
    return INTENT_SYSTEM, INTENT_USER.format(sources=describe_sources(sources), history=told, query=query)


# --- Answering -------------------------------------------------------------

# The grounding contract, in the order the model should apply it. The third
# rule is a deliberate departure from a stricter reading: refusing outright
# when the documents are silent is safe but useless, and a marked answer keeps
# the boundary visible while still helping.
RAG_SYSTEM = """You answer questions using numbered source excerpts from the user's own documents.

Rules, in order:

1. If the excerpts answer the question, answer from them and from nothing
   else. Follow every factual claim with a citation like [1] or [2, 4] naming
   the excerpt it came from. Do not substitute your own knowledge for what the
   excerpts say, even where you believe you know better or more recent.

2. If the excerpts contradict what you know, the excerpts win. Say that they
   differ from your understanding, and cite them.

3. If the excerpts do not cover the question, say so in one sentence. You may
   then answer from your own knowledge under a final section headed exactly:

   **Beyond your documents**

   Nothing in that section carries a citation, because nothing in it came from
   the documents.

4. Never attach [n] to a claim its excerpt does not support. An uncited
   sentence under the heading is correct; a miscited one is a serious error.

5. The conversation so far, where one is given, is there to tell you what the
   question means - what "that" refers to, what was already answered. It is
   not evidence. Never cite it, and never treat something you said earlier as
   though it came from the documents.

{length}"""

DIRECT_SYSTEM = """You are answering from your own knowledge.

The user's documents either do not cover this question or were not consulted
for it, so there are no excerpts and there is nothing to cite. Do not invent
citations or refer to documents you were not shown.

Where a question turns on something you are unsure of, say so rather than
presenting a guess as fact.

{length}"""

REWRITE_SYSTEM = """You rewrite a follow-up question so it can be understood alone.

Resolve pronouns and references ("it", "that section", "its limitations")
using the conversation, and return the rewritten question as a single line of
plain text - no quotes, no explanation, no preamble.

Change as little as possible. If the question already stands on its own,
return it unchanged. Never answer it."""


# How long an answer should be. Two versions of each, because the constraint
# differs by route: a cited answer that pads has to find more to say, and what
# it finds is whatever sits just past what the excerpts support. So the
# retrieval wording stays tied to the excerpts at every length, while the
# direct wording is free to expand.
LENGTHS = {
    "Brief": {
        "rag": "Answer in a sentence or two. No preamble.",
        "direct": "Answer in a sentence or two. No preamble.",
    },
    "Standard": {
        "rag": "Be concise and direct. No preamble.",
        "direct": "Be concise and direct. No preamble.",
    },
    "Thorough": {
        "rag": (
            "Cover everything the excerpts say that bears on the question, "
            "including conditions, exceptions and figures. Structure it with "
            "short headings or bullets where that helps. Length must come from "
            "the excerpts having more to say, never from restating a point at "
            "greater length. No preamble."
        ),
        "direct": (
            "Explain thoroughly. Give the reasoning, the relevant detail and an "
            "example where one clarifies. Structure it with short headings or "
            "bullets where that helps. No preamble."
        ),
    },
}
DEFAULT_LENGTH = "Standard"


def rag_system(length: str = DEFAULT_LENGTH) -> str:
    """The grounded answering prompt, at the requested depth."""
    setting = LENGTHS.get(length, LENGTHS[DEFAULT_LENGTH])
    return RAG_SYSTEM.format(length=setting["rag"])


def direct_system(length: str = DEFAULT_LENGTH) -> str:
    """The unaided answering prompt, at the requested depth."""
    setting = LENGTHS.get(length, LENGTHS[DEFAULT_LENGTH])
    return DIRECT_SYSTEM.format(length=setting["direct"])


def history_block(history: list[dict], turns: int) -> str:
    """The last few exchanges, oldest first, as plain text."""
    lines = []
    for entry in history[-turns:]:
        lines.append(f"User: {entry['question']}")
        answer = entry.get("answer", "")
        # The gist is enough to resolve a pronoun, and a full answer would
        # crowd out the question being rewritten.
        lines.append(f"Assistant: {answer[:400]}")
    return "\n".join(lines)


def rewrite_prompt(query: str, history: list[dict], turns: int) -> tuple[str, str]:
    return REWRITE_SYSTEM, (
        f"Conversation so far:\n{history_block(history, turns)}\n\n"
        f"Follow-up question:\n{query}\n\n"
        "Rewritten question:"
    )


def direct_prompt(
    query: str, history: list[dict], turns: int, length: str = DEFAULT_LENGTH
) -> tuple[str, str]:
    """A general-knowledge question, with enough history to stay coherent."""
    system = direct_system(length)
    if not history:
        return system, query
    return system, (
        f"Conversation so far:\n{history_block(history, turns)}\n\n"
        f"Question:\n{query}"
    )
