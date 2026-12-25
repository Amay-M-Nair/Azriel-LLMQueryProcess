"""One question as a stream of NDJSON events (ROADMAP 2.5)."""

from __future__ import annotations

import json
import queue
import threading
from typing import Callable, Iterator

from backend import query_processor, tracing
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
        # Written to be shown: a rate limit, a missing key.
        message = redact(str(error))
    else:
        log.exception("answering failed", exc_info=error)
        message = SOMETHING_WENT_WRONG
    event = {"type": "error", "message": message}
    retry_after = getattr(error, "retry_after", None)
    if retry_after is not None:
        event["retry_after"] = retry_after
    return line(event)


def peak_memory() -> str:
    """The most memory this process has held, for the host's log: "320 MB". Only Linux says."""
    try:
        import resource
    except ImportError:
        return "unknown"
    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB"


def ask_events(question: str, history: list[dict], filters: Filters | None, services,
               settle: Callable[[float], None] | None = None) -> Iterator[str]:
    """The events for one question. However it ends (answered, failed, or the reader gone), it is traced when tracing is
    on. `settle` is told what it cost, when it ran to its end and every call's cost is known."""
    kept: list = []          # the question's trace, as soon as there is one
    said: list[str] = []     # what the reader was sent
    try:
        yield from _events(question, history, filters, services, kept.append, said)
        cost = kept[0].cost if kept else None
        log.info("answered in %.0f s for $%s; peak memory %s", kept[0].total_seconds if kept else 0,
                 "?" if cost is None else f"{cost:.4f}", peak_memory())
        if settle is not None and cost is not None:
            settle(cost)
    finally:
        tracing.log_question(kept[0] if kept else None, "".join(said) or None)


def _events(question: str, history: list[dict], filters: Filters | None, services, on_trace, said: list[str]
            ) -> Iterator[str]:
    pending: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            with services.connect() as conn:
                store = services.store(conn, filters)
                plan = query_processor.process(
                    question, store=store, history=history, provider=services.provider,
                    on_stage=lambda text: pending.put(("stage", text)), connect=services.connect,
                    on_trace=on_trace,
                )
            pending.put(("plan", plan))
        except BaseException as error:  # reported to the client below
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
        "facets": trace.facets.result.model_dump() if trace.facets and trace.facets.result else None,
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
            said.append(plan.answer)
            yield line({"type": "token", "text": plan.answer})
        elif plan.message is not None:
            said.append(plan.message)
            yield line({"type": "message", "text": plan.message})
        elif plan.stream is not None:
            for piece in plan.stream():
                if piece:
                    said.append(piece)
                    yield line({"type": "token", "text": piece})
    except Exception as error:  # reported to the client
        yield error_event(error)
        return

    if trace.answer is not None:
        yield line({"type": "answer", "answer": trace.answer.model_dump()})
    if trace.verdict is not None:
        yield line(trace.verdict.as_event())
    yield line({
        "type": "done",
        "seconds": {stage: round(s, 3) for stage, s in trace.timings.items()},
        "total_seconds": round(trace.total_seconds, 3),        # up to the answer: what the reader waited for
        "after_seconds": round(trace.after_seconds, 3),        # the verdict, after the answer (7.4)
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
        "section": chunk.section or None, "kind": chunk.kind,
        "score": round(float(score), 4), "text": chunk.text,
    }
