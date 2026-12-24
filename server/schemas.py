"""What every model reply must look like (ROADMAP 3.1).

Six replies, six schemas:
- `IntentResult`   the classifier's: which intent, and whether to search.
- `RewriteResult`  the rewriter's: the follow-up as a question that stands alone.
- `QueryFacets`    the companies, periods and figure a filing question asks about
                   (NEO, after 3.3; for 4.3's filters).
- `SearchQueries`  more ways to search for a filing question (ROADMAP 5.2).
- `HypotheticalPassage`  a passage that would answer it, to search with (ROADMAP 5.3).
- `Answer`         the answer's: claims, each naming the excerpts it rests on,
                   or a decline that says what the filings do not cover.

They do two jobs. They are sent to the model as the JSON schema its reply must
follow (3.2), and they validate the reply before anything uses it (3.3), so a
reply the code acts on is data, not text that was guessed at. They are also the
API's models: the `answer` event is an `Answer` as JSON.

**The JSON schema stays inside Groq's strict mode.** Strict mode (constrained
decoding, on gpt-oss-20b and 120b) accepts a subset of JSON Schema: every
property required, every object closed (`additionalProperties: false`), and
optional values written as "this type or null". `response_schema()` produces
exactly that. Checks the subset may not support (lengths, ranges, patterns)
are pydantic validators instead: they never reach the schema, but they run on
every reply, and their message is what 3.3 feeds back to the model.

**Citation numbers depend on the question,** since each question has its own
excerpts. Pass `context={"sources": n}` when validating: with n > 0, every
claim cites at least one excerpt and every number is 1..n; with n = 0 (a
direct answer, nothing retrieved), no claim may cite anything. Without the
context, numbers are only checked to be positive.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from utils import config

#: The intents the classifier may name. Kept in step with
#: `backend.intent_classifier.INTENTS` by a test, so neither drifts.
IntentName = Literal["general", "calculation", "document_query", "summarization", "unknown"]

#: Longest rewritten question accepted. The rewriter also refuses a rewrite
#: many times longer than the question it came from (`looks_degenerate`).
MAX_REWRITE_CHARS = 500


class Reply(BaseModel):
    """A model reply: a closed object, validated before use.

    Types are strict: "no" is not false and "2" is not 2. Strict mode should
    never produce either, and a reply that does is wrong, not nearly right.
    """

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    @classmethod
    def schema_name(cls) -> str:
        """The name sent with the schema: lowercase, underscores (Groq: a-z, 0-9, _ and -, ≤64)."""
        return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def response_schema(cls) -> dict[str, Any]:
        """The JSON schema for the model, in Groq's strict subset.

        Pydantic's own schema, with every property made required (a field with
        a default is optional to pydantic, never to strict mode) and the
        keywords strict mode has no use for dropped: titles and defaults.
        """
        return _strict(cls.model_json_schema(mode="validation"))

    @classmethod
    def parse(cls, raw: str, sources: int | None = None):
        """Validate a raw JSON reply. Raises pydantic.ValidationError."""
        context = None if sources is None else {"sources": sources}
        return cls.model_validate_json(raw, context=context)


class IntentResult(Reply):
    """What kind of question this is, and whether answering it needs the filings."""

    intent: IntentName = Field(description="The kind of question.")
    requires_retrieval: bool = Field(description="True when the answer must come from the filings.")


class RewriteResult(Reply):
    """A follow-up question rewritten to stand on its own."""

    question: str = Field(description="The question, with every reference to the conversation resolved.")

    @field_validator("question")
    @classmethod
    def one_question(cls, value: str) -> str:
        if not value:
            raise ValueError("the rewritten question is empty")
        if "\n" in value:
            raise ValueError("the rewritten question must be a single line")
        if len(value) > MAX_REWRITE_CHARS:
            raise ValueError(f"the rewritten question is longer than {MAX_REWRITE_CHARS} characters")
        return value


#: The companies a question can name: the tracked tickers (`config.COMPANY_NAMES`).
Ticker = Literal[tuple(config.COMPANY_NAMES)]

#: A fiscal period as the filings number them: the whole year, or a quarter.
FiscalPeriod = Literal["FY", "Q1", "Q2", "Q3", "Q4"]


class AskedPeriod(Reply):
    """One company and period a question asks about. Null where the question does not say."""

    ticker: Ticker | None = Field(description="The company's ticker, or null when the question names none.")
    fiscal_year: int | None = Field(description="The company's fiscal year, or null when the question gives none.")
    fiscal_period: FiscalPeriod | None = Field(
        description="FY for a whole year, Q1-Q4 for a quarter, or null when the question gives no period.")

    @field_validator("fiscal_year")
    @classmethod
    def plausible_year(cls, value: int | None) -> int | None:
        if value is not None and not 1990 <= value <= 2100:
            raise ValueError(f"{value} is not a fiscal year")
        return value


class QueryFacets(Reply):
    """What a filing question is about: companies, periods and the figure asked for.

    Read from the question before the search (NEO, after 3.3), for 4.3's
    metadata filters to use. Recorded for now; nothing is filtered on it yet.
    """

    periods: list[AskedPeriod] = Field(
        description="Each company and period the question asks about. Empty when it names none.")
    metric: str | None = Field(
        description="The figure or topic asked about, in a few words (for example \"net income\"), or null.")

    @field_validator("metric")
    @classmethod
    def empty_is_none(cls, value: str | None) -> str | None:
        return value or None

    def keys(self) -> set[tuple[str | None, int | None, str | None]]:
        """The (ticker, fiscal_year, fiscal_period) triples asked about."""
        return {(p.ticker, p.fiscal_year, p.fiscal_period) for p in self.periods}


class SearchQueries(Reply):
    """More search queries for one filing question (ROADMAP 5.2, multi-query).

    Each is searched within the same filings as the question, and the lists
    are fused with RRF. Validated as the rewrite is: each a single non-empty
    line of bounded length, and no more than `config.MULTI_QUERY_COUNT`.
    """

    queries: list[str] = Field(description="The search queries, one line each.")

    @field_validator("queries")
    @classmethod
    def lines(cls, value: list[str]) -> list[str]:
        value = [q.strip() for q in value]
        if not value:
            raise ValueError("give at least one search query")
        if len(value) > config.MULTI_QUERY_COUNT:
            raise ValueError(f"give at most {config.MULTI_QUERY_COUNT} search queries, not {len(value)}")
        for q in value:
            if not q:
                raise ValueError("a search query is empty")
            if "\n" in q:
                raise ValueError("each search query must be a single line")
            if len(q) > MAX_REWRITE_CHARS:
                raise ValueError(f"a search query is longer than {MAX_REWRITE_CHARS} characters")
        return value


#: Longest hypothetical passage accepted (5.3): about the size of a chunk (160 words).
MAX_PASSAGE_CHARS = 1500


class HypotheticalPassage(Reply):
    """A passage written as a filing would answer the question (ROADMAP 5.3, HyDE).

    Embedded and searched with, never shown and never cited. Its figures are
    placeholders (the prompt asks; `backend.hyde.scrub` makes sure).
    """

    passage: str = Field(description="The passage, as the filing would word it, figures written as X.")

    @field_validator("passage")
    @classmethod
    def sized(cls, value: str) -> str:
        if not value:
            raise ValueError("the passage is empty")
        if len(value) > MAX_PASSAGE_CHARS:
            raise ValueError(f"the passage is longer than {MAX_PASSAGE_CHARS} characters")
        return value


class Claim(Reply):
    """One statement in an answer, and the excerpts it rests on."""

    text: str = Field(description="One atomic factual statement: one fact and at most one figure, naming its "
                                  "company, period and measure, without citation markers.")
    citations: list[int] = Field(description="The numbers of the excerpts that support this statement.")

    @field_validator("text")
    @classmethod
    def has_text(cls, value: str) -> str:
        if not value:
            raise ValueError("a claim must say something")
        return value

    @field_validator("citations")
    @classmethod
    def cites_excerpts(cls, value: list[int], info: ValidationInfo) -> list[int]:
        sources = (info.context or {}).get("sources")
        if any(n < 1 for n in value):
            raise ValueError("excerpt numbers start at 1")
        if sources is not None:
            if sources == 0 and value:
                raise ValueError("there are no excerpts to cite, so a claim cannot cite any")
            if sources > 0 and not value:
                raise ValueError("every claim must cite at least one excerpt")
            if any(n > sources for n in value):
                raise ValueError(f"there are only {sources} excerpts; cite numbers 1 to {sources}")
        # Repeats and order carry nothing: [2, 1, 2] cites what [1, 2] does.
        return sorted(set(value))


class Answer(Reply):
    """A cited answer, or a decline that says what the filings do not cover.

    - `declined` false: at least one claim. `decline_reason` may still name a
      part of the question the excerpts do not cover.
    - `declined` true: no claims, and `decline_reason` says what is missing.
    """

    claims: list[Claim] = Field(description="The answer, one statement at a time. Empty when declined.")
    declined: bool = Field(description="True when the excerpts do not answer the question at all.")
    decline_reason: str | None = Field(
        default=None,
        description="What the excerpts do not cover. Required when declined; otherwise null "
                    "unless part of the question is left unanswered.",
    )

    @model_validator(mode="after")
    def answers_or_declines(self) -> "Answer":
        if self.decline_reason is not None and not self.decline_reason:
            self.decline_reason = None
        if self.declined:
            if self.claims:
                raise ValueError("a declined answer has no claims")
            if not self.decline_reason:
                raise ValueError("a declined answer must say what the excerpts do not cover")
        elif not self.claims:
            raise ValueError("an answer that is not declined needs at least one claim")
        return self

    @property
    def cited(self) -> list[int]:
        """Every excerpt the answer cites, once, in order."""
        return sorted({n for claim in self.claims for n in claim.citations})

    def text(self) -> str:
        """The answer as prose: each claim followed by its citations, as "[1]" or "[2, 4]".

        This is what a reader sees and what the judge grades, so it uses the
        citation style the prompts have always asked for.
        """
        return "".join(self.pieces())

    def pieces(self) -> list[str]:
        """`text()` in the order it reads: one piece per claim, then the gap, if any.

        What the API sends as `token` events. The pieces join to `text()`
        exactly, so a client that only reads tokens shows the same answer.
        """
        if self.declined:
            return [self.decline_reason or ""]
        parts = [claim.text + (f" [{', '.join(map(str, claim.citations))}]" if claim.citations else "")
                 for claim in self.claims]
        if self.decline_reason:
            parts.append(self.decline_reason)
        return [part if i == 0 else " " + part for i, part in enumerate(parts)]


#: How well the excerpts a claim cites support it (ROADMAP 7.2).
Support = Literal["supported", "partly", "unsupported"]
SUPPORTS = ("supported", "partly", "unsupported")


class ClaimCheck(Reply):
    """The check of one claim against the excerpts it cites."""

    claim: int = Field(description="The claim's number, from 1.")
    verdict: Support = Field(description="supported, partly or unsupported.")
    reason: str = Field(description="One short sentence on what is missing or wrong; empty when supported.")

    @field_validator("claim")
    @classmethod
    def a_number(cls, value: int) -> int:
        if value < 1:
            raise ValueError("claim numbers start at 1")
        return value

    @model_validator(mode="after")
    def says_why(self) -> "ClaimCheck":
        if self.verdict != "supported" and not self.reason:
            raise ValueError(f"claim {self.claim} is {self.verdict}: say what is missing or wrong")
        return self


class ClaimChecks(Reply):
    """One check for every claim of an answer, in order (ROADMAP 7.2).

    Validated with `context={"sources": n}` (how `parse` passes it), where for this reply `n` is the
    number of claims: the checks must be claims 1..n, each once, in order.
    """

    checks: list[ClaimCheck] = Field(description="One check for each claim, in order.")

    @field_validator("checks")
    @classmethod
    def one_for_each_claim(cls, value: list[ClaimCheck], info: ValidationInfo) -> list[ClaimCheck]:
        claims = (info.context or {}).get("sources")
        numbers = [c.claim for c in value]
        if claims is not None and numbers != list(range(1, claims + 1)):
            raise ValueError(f"there are {claims} claims: give one check for each, numbered 1 to {claims} in order")
        return value


#: The filing a sub-question is searched in (6.1). No filing reports Q4 alone.
FilingPeriod = Literal["FY", "Q1", "Q2", "Q3"]

#: What the calculator can work out (`backend.calculator.OPERATIONS`).
Operation = Literal["q4", "difference", "growth", "share"]


class SubQuestion(Reply):
    """One step of a split question (ROADMAP 6.1): searched in one filing only."""

    question: str = Field(description="A search question that stands alone: the company, the period and the "
                                      "one figure or topic, in the filing's own words.")
    ticker: Ticker | None = Field(description="The company's ticker, or null.")
    fiscal_year: int | None = Field(description="The fiscal year of the filing to search, or null.")
    fiscal_period: FilingPeriod | None = Field(
        description="The filing to search: FY for the 10-K, Q1-Q3 for a 10-Q, or null.")

    @field_validator("question")
    @classmethod
    def one_line(cls, value: str) -> str:
        if not value:
            raise ValueError("a sub-question is empty")
        if "\n" in value or len(value) > MAX_REWRITE_CHARS:
            raise ValueError(f"a sub-question is one line of at most {MAX_REWRITE_CHARS} characters")
        return value


class Calculation(Reply):
    """A figure the calculator works out from two steps' figures (6.1)."""

    operation: Operation = Field(description="q4: full year less nine months; difference: later less earlier; "
                                             "growth: the change as a % of the earlier; share: first as a % "
                                             "of second.")
    inputs: list[int] = Field(description="The two step numbers it uses, in order: [full year, nine months] "
                                          "for q4, [later, earlier] for difference and growth, [part, whole] "
                                          "for share.")
    label: str = Field(description="What the result is, in a few words (\"Apple Q4 fiscal 2026 net sales\").")

    @field_validator("inputs")
    @classmethod
    def two_steps(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or value[0] == value[1]:
            raise ValueError("a calculation uses two different steps")
        return value


class Decomposition(Reply):
    """A question split into sub-questions, each in its own filing, and what to work out (ROADMAP 6.1)."""

    steps: list[SubQuestion] = Field(description="The sub-questions, in order. Step numbers start at 1.")
    calculations: list[Calculation] = Field(description="What to work out from the steps' figures. "
                                                        "Empty when nothing needs working out.")

    @model_validator(mode="after")
    def within_limits(self) -> "Decomposition":
        if not self.steps:
            raise ValueError("give at least one sub-question")
        if len(self.steps) > config.DECOMPOSE_MAX_STEPS:
            raise ValueError(f"give at most {config.DECOMPOSE_MAX_STEPS} sub-questions, not {len(self.steps)}")
        if len(self.calculations) > config.DECOMPOSE_MAX_STEPS:
            raise ValueError(f"give at most {config.DECOMPOSE_MAX_STEPS} calculations")
        for calc in self.calculations:
            if any(not 1 <= n <= len(self.steps) for n in calc.inputs):
                raise ValueError(f"calculation inputs are step numbers, 1 to {len(self.steps)}")
        return self


#: How a filing prints a figure's size, and what it counts.
Scale = Literal["units", "thousands", "millions", "billions"]
Unit = Literal["USD", "shares", "percent", "other"]


class StepFigure(Reply):
    """The figure one step asked for, as an excerpt prints it, or null when no excerpt gives it."""

    step: int = Field(description="The step number.")
    value: float | None = Field(description="The figure as printed, a minus sign for a figure in parentheses; "
                                            "null when no excerpt gives it.")
    unit: Unit | None = Field(description="What it counts, or null.")
    scale: Scale | None = Field(description="How the excerpt scales it (\"in millions\" is millions), or null.")
    citations: list[int] = Field(description="The excerpt numbers that print it. Empty when null.")

    @model_validator(mode="after")
    def complete(self) -> "StepFigure":
        if self.value is not None and (self.unit is None or self.scale is None or not self.citations):
            raise ValueError("a figure needs its unit, its scale and the excerpt that prints it")
        return self


class StepFigures(Reply):
    """The figures the calculation needs, read from the excerpts (6.1)."""

    figures: list[StepFigure] = Field(description="One entry per step asked for.")


class SortedExcerpts(Reply):
    """The pool's excerpts, sorted by what they give the answer (NEO, "A wide pool and a sorter")."""

    states: list[int] = Field(description="Every excerpt that prints what the question asks for, clearest first.")
    completes: list[int] = Field(description="Every excerpt that adds the comparison, parts, conditions or reasons.")
    maybe: list[int] = Field(description="Other excerpts on the same item and period that might help.")


REPLIES: tuple[type[Reply], ...] = (IntentResult, RewriteResult, QueryFacets, SearchQueries, HypotheticalPassage,
                                      Answer, Decomposition, StepFigures, SortedExcerpts)


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic's JSON schema rewritten into Groq's strict subset."""
    schema = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("title", None)
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for key, value in node.items():
                if key in ("properties", "$defs"):
                    # Names, not keywords: a field called "title" stays.
                    for child in value.values():
                        walk(child)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return schema
