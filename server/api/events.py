"""One question as a stream of NDJSON events (ROADMAP 2.5).

One JSON object per line, in this order:

    {"type": "stage",   "text": "Working out what you are asking"}     while it works, live
    {"type": "route",   "intent": ..., "route": ..., "searched_for": ..., "rewritten": ..., "facets": ..., "split": ...}
    {"type": "sources", "items": [{"n": 1, "filing": "AAPL 10-K FY2026", ...}, ...]}   when retrieval ran
    {"type": "token",   "text": "..."}                                   the answer's text, a claim at a time
    {"type": "answer",  "answer": {"claims": [...], "declined": ..., "decline_reason": ...}}
                                                                         the same answer as data (3.3),
                                                                         when a model wrote one
    {"type": "message", "text": "..."}                                   instead of tokens, when there is
                                                                         nothing to answer ("ask a question")
    {"type": "done",    "seconds": {...}, "tokens": {...}, "cost": ..., "api_calls": ..., "invalid_replies": ...}
    {"type": "error",   "message": "...", "retry_after": 12}            instead of done, if it failed

`n` in sources is the number the answer cites as [n], and the number in each
claim's `citations`. The answer is generated whole and validated before any of
it is sent (Groq's strict mode does not stream, NEO 3.2), so its tokens arrive
together; `answer` carries the same answer as `schemas.Answer`. Phase 7 adds a
verdict event without changing these.

The pipeline itself is unchanged: `query_processor.process` runs in a worker
thread so its progress callbacks can be sent while it works, then the answer
stream is relayed token by token.
"""

from __future__ import annotations

import json
import queue
import threading
from typing import Iterator

from backend import query_processor
from backend.providers.base import ProviderError, ProviderNotReady
from db.store import Filters
from utils import logs
from utils.logs import redact

log = logs.get(__name__)

SOMETHING_WENT_WRONG = "Something went wrong while answering. Please try again in a moment."


def line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


def error_event(error: BaseException) -> str:
    if isinstance(error, (ProviderError, ProviderNotReady)):
        # Written to be shown: a rate limit, a missing key, a refusal.
        message = redact(str(error))
    else:
        log.exception("answering failed", exc_info=error)
        message = SOMETHING_WENT_WRONG
    event = {"type": "error", "message": message}
    retry_after = getattr(error, "retry_after", None)
    if retry_after is not None:
        event["retry_after"] = retry_after
    return line(event)


def ask_events(question: str, history: list[dict], filters: Filters | None, services) -> Iterator[str]:
    """The events for one question. `services` is an `api.services.Services`."""
    pending: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            with services.connect() as conn:
                store = services.store(conn, filters)
                plan = query_processor.process(
                    question, store=store, history=history, provider=services.provider,
                    on_stage=lambda text: pending.put(("stage", text)),
                )
            pending.put(("plan", plan))
        except BaseException as error:          # noqa: BLE001 - reported to the client below
            pending.put(("failed", error))

    threading.Thread(target=work, name="ask", daemon=True).start()
    while True:
        kind, value = pending.get()
        if kind == "stage":
            yield line({"type": "stage", "text": value})
        elif kind == "failed":
            yield error_event(value)
            return
        else:
            plan = value
            break

    trace = plan.trace
    yield line({
        "type": "route",
        "intent": trace.intent.name if trace.intent else None,
        "route": trace.route.name if trace.route else None,
        "searched_for": trace.search_query,
        "rewritten": bool(trace.rewrite and trace.rewrite.query != trace.query.cleaned),
        # What the question asks about (NEO, after 3.3), or null when not read.
        "facets": trace.facets.result.model_dump() if trace.facets and trace.facets.result else None,
        # The split route (6.1): its sub-questions and what the calculator worked out, or null.
        "split": ({"steps": [s.sub.question for s in trace.split.steps],
                   "worked": [w.line or f"{w.calculation.label}: not worked out ({w.missing})"
                              for w in trace.split.worked]}
                  if trace.split and trace.split.plan else None),
    })
    if trace.retrieved:
        yield line({"type": "sources", "items": [source(n, chunk, score)
                                                 for n, (chunk, score) in enumerate(trace.retrieved, start=1)]})
    try:
        if plan.answer is not None:
            yield line({"type": "token", "text": plan.answer})
        elif plan.message is not None:
            yield line({"type": "message", "text": plan.message})
        elif plan.stream is not None:
            for piece in plan.stream():
                if piece:
                    yield line({"type": "token", "text": piece})
    except Exception as error:                  # noqa: BLE001 - reported to the client
        yield error_event(error)
        return

    if trace.answer is not None:
        yield line({"type": "answer", "answer": trace.answer.model_dump()})
    yield line({
        "type": "done",
        "seconds": {stage: round(s, 3) for stage, s in trace.timings.items()},
        "total_seconds": round(trace.total_seconds, 3),
        "tokens": trace.tokens,
        "cost": trace.cost,
        "api_calls": trace.api_calls,
        "invalid_replies": len(trace.invalid),
        "notes": trace.notes,
    })


def source(n: int, chunk, score: float) -> dict:
    return {
        "n": n, "filing": chunk.source, "ticker": chunk.ticker, "form": chunk.form,
        "fiscal_year": chunk.fiscal_year, "fiscal_period": chunk.fiscal_period,
        "accession": chunk.accession, "chunk_id": chunk.chunk_id,
        "start_char": chunk.start_char, "end_char": chunk.end_char,
        # 9.2: the UI shows a table chunk as a table, and the section it came from (4.1, 4.2).
        "section": chunk.section or None, "kind": chunk.kind,
        "score": round(float(score), 4), "text": chunk.text,
    }
