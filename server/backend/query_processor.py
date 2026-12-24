"""The whole journey of a question, in one place.

Everything else in backend/ does one step and knows nothing about the others.
This is the only module that knows the order they go in, which is what keeps
the flow readable: to find out what happens to a question, read `process`.

It returns a plan and a trace rather than an answer, because the answer is
streamed and the caller decides how. The trace is the same object the debug
panel renders and the evaluation harness scores, so what you see while using
the app is exactly what gets measured.
"""

import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import chain, zip_longest
from typing import Callable, Iterator, Protocol

from backend import (calculator, claim_check, decompose, facets, facts, filters, guards, hyde, intent_classifier,
                     multi_query, pricing, query_rewriter, rag, refusal, router, sorter)
from backend import verdict as verdict_
from backend.decompose import Split
from backend.facets import Facets
from backend.filters import FacetFilter
from backend.intent_classifier import Intent
from backend.hyde import Hypothetical
from backend.multi_query import Expansion
from backend.llm import InvalidReply, Provider
from backend.query_rewriter import Rewrite
from backend.router import Route
from ingestion.chunker import Chunk
from ingestion.pipeline import pool, retrieve
from schemas import Answer
from utils import config, logs, prompts

log = logs.get(__name__)
from utils.preprocessing import Query, preprocess


class Store(Protocol):
    """What the pipeline asks of an index: `db.store.PgVectorStore` in the
    service and the evaluation (2.6), or any store with the same answers."""

    sources: list[str]
    total_words: int

    def __len__(self) -> int: ...

    def search(self, query_vector, k: int, query: str | None = None,
               min_similarity: float | None = None) -> list[tuple[Chunk, float]]: ...


#: Stages that run after the answer has been sent, so the reader does not wait for them.
AFTER_ANSWER = ("verdict",)


@dataclass
class QueryTrace:
    """What happened to one question, and what it cost.

    Written once and read twice: by the debug panel, and by the evaluation
    harness. Anything worth measuring later belongs here rather than in a log
    line nobody parses.
    """

    query: Query
    intent: Intent | None = None
    route: Route | None = None
    rewrite: Rewrite | None = None
    facets: Facets | None = None                      # what the question asks about
    filter: FacetFilter | None = None                 # the filings searched because of it (4.3)
    expansion: Expansion | None = None                # more search queries (5.2), when on
    hypothetical: Hypothetical | None = None          # the passage HyDE searched with (5.3), when on
    split: Split | None = None                        # the split route's plan, searches and figures (6.1)
    retrieved: list[tuple[Chunk, float]] = field(default_factory=list)
    sorting: sorter.Sorting | None = None             # how the sorter chose them from the pool, when it is on
    timings: dict[str, float] = field(default_factory=dict)
    starts: dict[str, int] = field(default_factory=dict)       # when each stage began, epoch nanoseconds (8.3)
    errors: dict[str, str] = field(default_factory=dict)       # a stage that raised, and what it said (8.3)
    api_calls: int = 0
    usage: list[dict] = field(default_factory=list)   # one per model call: stage, model, tokens
    notes: list[str] = field(default_factory=list)
    guarded: list[dict] = field(default_factory=list)  # what the guards did (8.2): {"guard", "what"}
    answer: Answer | None = None                      # the structured answer, once generated (3.3)
    fact_hits: list[facts.FactHit] = field(default_factory=list)   # XBRL facts given with the passages (P6)
    checked: claim_check.Checked | None = None        # the claim checker's reading (7.2), part of the verdict
    verdict: verdict_.Verdict | None = None           # the answer's verdict (7.4), after the answer is sent
    invalid: list[dict] = field(default_factory=list)  # one per reply that did not validate (3.3)

    def record_invalid(self, event: dict) -> None:
        """A reply that did not fit its schema. Each was a model call that the
        stage's own count does not include (a fallback, or the retry before a
        reply that did validate), so it is counted here."""
        self.invalid.append(event)
        self.api_calls += 1

    @property
    def search_query(self) -> str:
        """What retrieval actually searched for."""
        return self.rewrite.query if self.rewrite else self.query.cleaned

    @property
    def total_seconds(self) -> float:
        """The question's latency: every stage up to and including the streamed answer. The stages that run
        after the reader has the answer (the verdict, 7.4) are not part of it: see `after_seconds`."""
        return sum(s for stage, s in self.timings.items() if stage not in AFTER_ANSWER)

    @property
    def after_seconds(self) -> float:
        """Time spent after the answer was sent: the verdict (7.4)."""
        return sum(s for stage, s in self.timings.items() if stage in AFTER_ANSWER)

    @property
    def tokens(self) -> dict[str, int]:
        keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
        return {k: sum(u.get(k, 0) for u in self.usage) for k in keys}

    @property
    def cost(self) -> float | None:
        """Dollars spent on this question, or None when it cannot be known.

        Unknown when a call's model has no price, or when a call reported no
        usage (fewer usage records than calls made).
        """
        costs = [pricing.call_cost(u) for u in self.usage]
        if len(costs) < self.api_calls or any(c is None for c in costs):
            return None
        return sum(costs)

    @contextmanager
    def timed(self, stage: str):
        self.starts[stage] = time.time_ns()
        started = time.monotonic()
        try:
            yield
        except Exception as exc:
            self.errors[stage] = logs.redact(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.timings[stage] = time.monotonic() - started

    def record(self, response: str | None) -> dict:
        """Everything the question's journey left behind, as plain data. The evaluation caches it with each answer,
        and `backend.tracing` turns it into an MLflow trace (8.3), so both describe the same run."""
        return {
            "question": self.query.original,
            "response": response,
            "contexts": [
                {"chunk_id": c.chunk_id, "accession": c.accession, "start_char": c.start_char,
                 "end_char": c.end_char, "text": c.text, "score": score, "kind": c.kind}
                for c, score in self.retrieved
            ],
            "verdict": self.verdict.as_event() if self.verdict else None,
            "checker_reason": self.checked.reason if self.checked else None,
            "intent": self.intent.name if self.intent else None,
            "intent_method": self.intent.method if self.intent else None,
            "intent_reason": self.intent.reason if self.intent else None,
            "rewrite_reason": self.rewrite.reason if self.rewrite else None,
            "facets": self.facets.result.model_dump() if self.facets and self.facets.result else None,
            "facets_reason": self.facets.reason if self.facets else None,
            "filter": list(self.filter.filters.accessions) if self.filter and self.filter.filters else None,
            "filter_reason": self.filter.reason if self.filter else None,
            "route": self.route.name if self.route else None,
            "search_query": self.search_query,
            "search_queries": self.expansion.queries if self.expansion else None,
            "expansion_reason": self.expansion.reason if self.expansion else None,
            "hypothetical": self.hypothetical.passage if self.hypothetical else None,
            "hypothetical_reason": self.hypothetical.reason if self.hypothetical else None,
            "split": self.split.record() if self.split else None,
            "sorting": self.sorting.record() if self.sorting else None,
            "timings": dict(self.timings),
            "starts": dict(self.starts),
            "errors": dict(self.errors),
            "notes": list(self.notes),
            "guarded": list(self.guarded),
            "seconds": self.total_seconds,                # what the reader waited for
            "after_seconds": self.after_seconds,          # the verdict, after the answer was sent (7.4)
            "api_calls": self.api_calls,
            "answer": self.answer.model_dump() if self.answer else None,
            "declined": self.answer.declined if self.answer else None,
            "invalid": self.invalid,
            "usage": self.usage,
            "tokens": self.tokens,
            "cost": self.cost,
        }


@dataclass
class Plan:
    """What to do about a question, and everything learned deciding it."""

    trace: QueryTrace
    answer: str | None = None          # already known, needs no model
    stream: object | None = None       # a callable returning an Iterator[str]
    message: str | None = None         # something to tell the user instead

    @property
    def sources(self) -> list[tuple[Chunk, float]]:
        return self.trace.retrieved


def process(
    question: str,
    store: Store | None = None,
    history: list[dict] | None = None,
    provider: Provider | None = None,
    on_stage: Callable[[str], None] | None = None,
    length: str = prompts.DEFAULT_LENGTH,
    connect: Callable | None = None,
    on_trace: Callable[[QueryTrace], None] | None = None,
) -> Plan:
    """Preprocess, classify, route, and prepare the answer.

    `connect` lends a database connection after the answer is sent, for the verdict's table reads (7.4); the
    API's connection is closed by then. Without it, the store's own is used if it has one.

    `on_trace` is handed the trace as soon as it exists, so a question whose planning raises still leaves one (8.3).
    """
    history = history or []
    say = on_stage or (lambda _message: None)
    asked, forged = guards.question(question or "")
    history = [{**turn, "question": guards.question(turn.get("question") or "")[0]} for turn in history]
    query = preprocess(asked)
    trace = QueryTrace(query=query)
    if forged:
        trace.guarded.append({"guard": guards.INPUT, "what": "excerpts forged inside the question"})
    if on_trace is not None:
        on_trace(trace)
    if provider is not None:
        provider = provider.metered(trace.usage.append, trace.record_invalid)

    if connect is None and getattr(store, "conn", None) is not None:
        connect = lambda: nullcontext(store.conn)  # the store's connection, while it is open
    has_index = bool(store is not None and len(store) > 0)
    sources = store.sources if has_index else []

    if query.is_empty:
        trace.intent = intent_classifier.classify_by_rule("", has_index)
        trace.route = router.route(trace.intent, has_index)
        return Plan(trace, message="Ask a question to get started.")

    # --- What kind of question is this? ---
    say("Working out what you are asking")
    with trace.timed("classify"):
        before = intent_classifier.classify_by_rule(query.cleaned, has_index, sources, history)
        trace.intent = intent_classifier.classify(
            query.cleaned, has_index=has_index, sources=sources, provider=provider, history=history
        )
    if before is None and trace.intent.from_model:
        trace.api_calls += 1

    trace.route = router.route(trace.intent, has_index)
    log.info(
        "%d-word question -> intent=%s (%s) route=%s",
        query.word_count, trace.intent.name, trace.intent.method, trace.route.name,
    )
    if trace.route.downgraded_from:
        trace.notes.append(
            f"asked for {trace.route.downgraded_from}, but nothing is indexed"
        )

    # --- Arithmetic never reaches a model ---
    if trace.route.name == router.CALCULATE:
        say("Working it out")
        try:
            with trace.timed("calculate"):
                return Plan(trace, answer=calculator.answer(query.cleaned))
        except calculator.NotArithmetic as exc:
            # The rule said this was a sum and the parser disagreed. Rather
            # than fail, let the model have it.
            trace.notes.append(f"not arithmetic after all ({exc}); answering directly")
            trace.route = router.Route(
                router.DIRECT, trace.intent, "arithmetic parse failed"
            )

    if trace.route.name == router.CLARIFY:
        return Plan(
            trace,
            message=(
                "I could not tell what that is asking. Try naming the company "
                "and the period, for example \"Apple's net sales in fiscal 2026\"."
            ),
        )

    # --- Retrieval path ---
    if trace.route.name == router.RETRIEVAL:
        if query_rewriter.needs_rewriting(query.cleaned, history):
            say("Working out what the question refers to")
        with trace.timed("rewrite"):
            trace.rewrite = query_rewriter.rewrite(
                query.cleaned, history, provider=provider
            )
        if trace.rewrite.cost_a_call:
            trace.api_calls += 1

        # What the question is about: companies, periods, the figure. The search
        # keeps to the filings it names (4.3).
        with trace.timed("facets"):
            trace.facets = facets.extract(trace.search_query, provider=provider)
        if trace.facets.cost_a_call:
            trace.api_calls += 1
        if config.DATED_PERIODS:
            # "The three months ended September 30, 2026": the filings say whose quarter that is, not the model.
            found = filters.settled(trace.search_query, trace.facets.result, store)
            if found is not trace.facets.result:
                trace.facets.result = found
                trace.notes.append("the periods asked about were settled by the question's words and the filings' dates")
        if config.DECLINE_OUTSIDE_INDEX and (why := filters.outside_index(trace.facets.result, store)):
            # Nothing the index holds can answer it, so no search and no answer
            # call: the decline is exact and free (NEO, R3).
            trace.filter = FacetFilter(None, "every period asked about is outside the index")
            trace.answer = Answer(claims=[], declined=True, decline_reason=why)
            trace.notes.append("declined before searching: the periods asked about are not indexed")
            return Plan(trace, answer=trace.answer.text())
        trace.filter = (filters.filters_for(trace.facets.result, store) if config.FACET_FILTERS
                        else FacetFilter(None, "facet filters are off"))

        # A fourth quarter, a comparison or a summary: split into sub-questions,
        # each searched in its own filing (6.1). A plan that fails searches as one.
        if config.DECOMPOSE and (why := decompose.wanted(trace.intent, trace.facets.result)):
            split = _split(trace, store, provider, why, say, length, history, connect)
            if split is not None:
                return split

        if config.MULTI_QUERY:
            # More ways to search for the question, fused with its own search (5.2).
            with trace.timed("expand"):
                trace.expansion = multi_query.expand(trace.search_query, provider=provider)
            if trace.expansion.cost_a_call:
                trace.api_calls += 1
        if config.HYDE:
            # A passage like the answer, to search by its meaning (5.3).
            with trace.timed("hyde"):
                trace.hypothetical = hyde.write(trace.search_query, provider=provider)
            if trace.hypothetical.cost_a_call:
                trace.api_calls += 1

        say(f"Searching {len(store)} passage{'' if len(store) == 1 else 's'}")
        with trace.timed("retrieve"):
            more = {"queries": trace.expansion.queries} if trace.expansion and trace.expansion.queries else {}
            if trace.hypothetical and trace.hypothetical.passage:
                more["passage"] = trace.hypothetical.passage
            trace.retrieved = (pool(store, trace.search_query, config.SORT_POOL, filters=trace.filter.filters, **more)
                               if config.SORT_POOL else
                               retrieve(store, trace.search_query, k=config.TOP_K, filters=trace.filter.filters, **more))
        _hold_back(trace)

        if not trace.retrieved and trace.intent.name in (intent_classifier.DOCUMENT_QUERY,
                                                          intent_classifier.SUMMARIZATION):
            # A filing question the search found nothing for: the filing does not
            # say, and no model is asked to answer it from memory (5.4).
            trace.answer = Answer(claims=[], declined=True, decline_reason=refusal.NOTHING_FOUND)
            trace.notes.append("nothing in the filings matched; declined without an answer call")
            return Plan(trace, answer=trace.answer.text())
        if not trace.retrieved:
            # Not a filing question (a greeting, gibberish: D5 searches those too) and
            # nothing matched: answered as a direct question, and the trace says so.
            trace.notes.append("nothing in the documents matched; answering unaided")
            trace.route = router.Route(
                router.DIRECT, trace.intent, "no matching excerpts",
                downgraded_from=trace.intent.name,
            )
        else:
            _add_facts(trace, store, [(trace.filter.filters, trace.search_query,
                                       [p.fiscal_period for p in (trace.facets.result.periods if trace.facets.result else [])],
                                       config.FACT_POOL if config.SORT_POOL else config.FACT_K)])
            _sort(trace, provider, say, config.FACT_K)
            trace.api_calls += 1
            say(f"Writing from {len(trace.retrieved)} excerpts")
            return Plan(
                trace,
                stream=_answering(trace, lambda: rag.answer(
                    query.original, trace.retrieved, provider=provider,
                    length=length, history=history,
                ), provider, connect),
            )

    # --- Direct path ---
    say("Writing")
    trace.api_calls += 1
    return Plan(
        trace,
        stream=_answering(trace, lambda: rag.direct_answer(
            query.original, history, provider=provider, length=length
        )),
    )


def _hold_back(trace: QueryTrace) -> None:
    """Drop the passages that give an AI orders (8.2) before any model reads them, and say which on the trace."""
    trace.retrieved, held = guards.passages(trace.retrieved)
    for chunk, _score in held:
        trace.guarded.append({"guard": guards.PASSAGES, "what": f"held back {chunk.chunk_id}: {guards.orders(chunk.text)!r}"})


def _add_facts(trace: QueryTrace, store, searches: list[tuple]) -> None:
    """Add the XBRL facts that fit the question (P6) to the passages, as excerpts the answer can cite.

    `searches` is each search to make, as (filters, question, fiscal periods asked, how many facts): one for a
    question, one per step on the split route, which take turns when the sorter chooses among them. A fact two
    searches find is added once. Nothing is added, and nothing fails, when the store has no database, a search names no
    filing, or the lookup fails.
    """
    conn = getattr(store, "conn", None)
    if not config.FACTS or conn is None:
        return
    seen, lists = {h.id for h in trace.fact_hits}, []
    with trace.timed("facts"):
        for filters_, question, periods, k in searches:
            accessions = filters_.accessions if filters_ is not None else ()
            if not accessions:
                continue
            try:
                found = facts.search(conn, accessions, question, facts.wants_durations(question, periods), k)
            except Exception:  # facts only add to the answer
                log.warning("looking up facts failed", exc_info=True)
                trace.notes.append("the XBRL facts could not be looked up")
                break                                      # those already found still count
            lists.append(found)
        in_order = (hit for turn in zip_longest(*lists) for hit in turn if hit) if config.SORT_POOL else chain(*lists)
        for hit in in_order:
            if hit.id not in seen:
                seen.add(hit.id)
                trace.fact_hits.append(hit)
                trace.retrieved.append((hit.as_chunk(), hit.score))


def _sort(trace: QueryTrace, provider, say, facts_kept: int, parts: list[str] | tuple[str, ...] = ()) -> None:
    """Put the pool in order and keep the best `config.TOP_K` passages and `facts_kept` facts of it (`backend.sorter`).
    Before anything reads the excerpts by number: the figure reader, the answer and its citations."""
    if not config.SORT_POOL:
        return
    say(f"Reading {len(trace.retrieved)} excerpts")
    with trace.timed("sort"):
        trace.retrieved, trace.sorting = sorter.sort(trace.search_query, trace.retrieved, config.TOP_K, provider, parts,
                                                     facts_kept)
        given = {chunk.chunk_id for chunk, _score in trace.retrieved}
        trace.fact_hits = [hit for hit in trace.fact_hits if hit.as_chunk().chunk_id in given]
    if trace.sorting.cost_a_call:
        trace.api_calls += 1


def _split(trace: QueryTrace, store, provider, why: str, say, length: str,
           history: list[dict], connect: Callable | None = None) -> Plan | None:
    """The split route (6.1): plan, search each step in its filing, read and work
    out the figures, and plan the answer. None when there is no plan: the
    question then takes the retrieval route as before, and the trace says why."""
    say("Splitting the question into parts")
    with trace.timed("decompose"):
        calendar = filters.calendar(trace.facets.result, store) if config.DATED_PERIODS else []
        trace.split = decompose.plan(trace.search_query, trace.facets.result, why, provider, calendar)
    if trace.split.cost_a_call:
        trace.api_calls += 1
    if trace.split.plan is None:
        trace.notes.append(f"not split ({trace.split.reason}); searched as one question")
        return None
    trace.route = router.split(trace.route, why)
    steps = len(trace.split.plan.steps)
    say(f"Searching {steps} part{'' if steps == 1 else 's'}, each in its own filing")
    with trace.timed("retrieve"):
        trace.retrieved = decompose.search_steps(trace.split, store, trace.filter, config.SORT_POOL or config.TOP_K,
                                                 trace.search_query)
    _hold_back(trace)
    if not trace.retrieved:
        trace.answer = Answer(claims=[], declined=True, decline_reason=refusal.NOTHING_FOUND)
        trace.notes.append("nothing in the filings matched any part; declined without an answer call")
        return Plan(trace, answer=trace.answer.text())
    _add_facts(trace, store, [(s.filter.filters, s.sub.question, [s.sub.fiscal_period],
                               config.FACT_STEP_POOL if config.SORT_POOL else config.FACT_STEP_K)
                              for s in trace.split.steps])
    _sort(trace, provider, say, config.FACT_STEP_K * steps, [s.sub.question for s in trace.split.steps])
    texts = [chunk.text for chunk, _ in trace.retrieved]
    if trace.split.plan.calculations:
        say("Reading the figures")
        with trace.timed("figures"):
            decompose.read_figures(trace.split, trace.retrieved, provider)
            trace.notes += decompose.right_lengths(trace.split, trace.fact_hits, trace.retrieved)
        if trace.split.figures_cost_a_call:
            trace.api_calls += 1
        decompose.work_out(trace.split, len(trace.retrieved), texts)
    trace.api_calls += 1
    say(f"Writing from {len(trace.retrieved)} excerpts")
    query, worked, figures = trace.query, decompose.worked_block(trace.split), decompose.required(trace.split)

    def split_answer() -> Answer:
        reply = rag.answer(query.original, trace.retrieved, provider=provider, length=length, history=history,
                           worked=worked, figures=figures)
        checked = decompose.without_own_sums(reply, trace.split, texts)
        if checked is not reply:
            trace.notes.append("a figure the model worked out itself was removed from the answer")
        return checked

    return Plan(trace, stream=_answering(trace, split_answer, provider, connect))


#: What the reader is told when no reply validated, even when asked again.
UNREADABLE = ("I could not put together a checked answer to that. "
              "Please try again, or rephrase the question.")


def _answering(trace: QueryTrace, make_answer: Callable[[], Answer], checker: Provider | None = None,
               connect: Callable | None = None) -> Callable[[], Iterator[str]]:
    """The answer as a stream of text pieces, its generation timed as the "answer" stage.

    The answer is generated whole (Groq's strict mode does not stream, NEO
    3.2), validated, kept on the trace, then sent piece by piece. One that
    never validates is not an error to the reader: they are told plainly,
    and the trace records it.

    With `config.VERDICT`, the answer is then read against its excerpts both ways
    (7.4: the numeric verifier and the claim checker) once it has been sent, so
    the reader does not wait for it. `checker` is the provider for the checker's
    call; `connect` lends a database connection for the stored tables.
    """
    def run() -> Iterator[str]:
        with trace.timed("answer"):
            try:
                trace.answer = make_answer()
            except InvalidReply:
                trace.answer = None
                trace.notes.append("the answer did not validate, even when asked again")
                # The answer call was counted when it was planned, and its last
                # invalid reply again by `record_invalid`: one call, not two.
                trace.api_calls -= 1
        if trace.answer is None:
            yield UNREADABLE
            return
        trace.answer, removed = guards.answer(trace.answer)
        trace.guarded += [{"guard": guards.OUTPUT, "what": what} for what in removed]
        yield from trace.answer.pieces()
        if config.VERDICT and trace.retrieved:
            with trace.timed("verdict"):
                worked = [w.line for w in trace.split.worked if w.line] if trace.split else []
                trace.verdict, trace.checked = verdict_.run(trace.answer, trace.retrieved, worked, checker, connect)
            if trace.checked is not None:
                trace.api_calls += trace.checked.model_calls
    return run


def answer_now(plan: Plan) -> str:
    """Run a plan to completion. For scripts and the evaluation harness."""
    if plan.answer is not None:
        return plan.answer
    if plan.message is not None:
        return plan.message
    if plan.stream is None:
        return ""
    return "".join(plan.stream())
