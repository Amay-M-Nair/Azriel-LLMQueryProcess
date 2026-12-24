"""One question as an MLflow trace: a span per stage (ROADMAP 8.3).

    mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db      # from the repository root, to read them

The spans are built from a finished question's record (`QueryTrace.record`), not while it is answered, so:
- MLflow can neither slow an answer down nor break one;
- an answer the evaluation cached becomes a trace with no model call (`evaluation/tracking.py`).

`stages` is the reading of a record and knows nothing about MLflow; `export` writes it. In the API it is off
unless `TRACING=1` (`config.TRACING`): a trace holds the visitor's question and answer.

A stage's span holds what it was given, what it decided and why, and its model calls (model, host, tokens, cost).
It is an error when the stage raised, and also when its call failed and the pipeline carried on with a fallback:
that answer looks normal, and only its trace says otherwise.

What a guard did (8.2) is a `guard:` span inside the stage it acted on, and the trace's `guards` tag names the guards
that acted, so `tags.guards != 'none'` lists those questions.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

from backend import guards, pricing
from utils import config, logs, prompts

log = logs.get(__name__)

QUESTIONS = "grounded-qa/questions"        # the app's own questions
EVALUATION = "grounded-qa/evaluation"      # the ablation runs, each with its answers' traces
ATTACKS = "grounded-qa/attacks"            # the adversarial runs (8.1, 8.2)

#: A model call's stage, where its span has another name: the checker's call is part of the verdict (7.4).
SPAN_OF_CALL = {"check": "verdict"}
KINDS = {"guard": "GUARDRAIL", "retrieve": "RETRIEVER", "facts": "RETRIEVER", "calculate": "TOOL", "verdict": "EVALUATOR"}
FACTS_FAILED = "the XBRL facts could not be looked up"      # the note `query_processor._add_facts` leaves


@dataclass
class Stage:
    """One span: a stage of the pipeline, or a step inside one."""

    name: str
    seconds: float | None = None               # None for a step that was not timed apart from its stage
    start_ns: int = 0
    inputs: dict = field(default_factory=dict)
    outputs: object = None
    attributes: dict = field(default_factory=dict)
    error: str | None = None
    steps: list[Stage] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return KINDS.get(self.name.split(":")[0], "LLM" if self.attributes.get("calls") else "CHAIN")


# --- Reading a record -------------------------------------------------------------------

def _passages(contexts: list[dict], facts: bool) -> list[dict]:
    """The XBRL facts, or the passages, in the shape MLflow's page shows as documents, numbered as the answer cites
    them (the sorter mixes the two)."""
    return [{"page_content": c["text"], "id": c["chunk_id"],
             "metadata": {"n": n, "accession": c["accession"], "score": c["score"], "kind": c.get("kind"),
                          "start_char": c["start_char"], "end_char": c["end_char"]}}
            for n, c in enumerate(contexts, start=1) if (c.get("kind") == "fact") is facts]


#: The stage each guard acts on. The input guard comes before any stage, so it is shown on the first.
GUARDED_STAGE = {guards.PASSAGES: "retrieve", guards.OUTPUT: "answer", "prompt": "answer"}


def guarded(record: dict) -> dict[str, list[str]]:
    """What each guard did to this question: {guard: [what, ...]}. "prompt" is the answer prompt's rule on private
    details: the model declines by it itself, so no guard's code runs."""
    out: dict[str, list[str]] = {}
    for done in record.get("guarded") or []:
        out.setdefault(done["guard"], []).append(done["what"])
    if guards.OUTPUT not in out and (record.get("answer") or {}).get("decline_reason") == prompts.WITHHELD:
        out["prompt"] = ["declined by the rule on private details"]
    return out


def refused_by_guard(record: dict) -> tuple[str, str] | None:
    """(stage, why) when a question was declined and a guard is where to look, or None. Passages held back count even
    when the model then declined by itself: what they said was not there to answer from."""
    did = guarded(record) if record.get("declined") else {}
    for guard in (guards.OUTPUT, "prompt", guards.PASSAGES):
        # a decline the output guard only reworded was the model's own
        if what := [w for w in did.get(guard, []) if not w.startswith("a decline")]:
            return GUARDED_STAGE[guard], f"the {guard} guard: {'; '.join(what)}"
    return None


def _fallback(reason: str | None) -> str | None:
    """The reason, when it says the stage's call failed and a fallback was used."""
    return reason if reason and "call failed" in reason else None


def _split_steps(split: dict) -> list[Stage]:
    return [Stage(f"retrieve:step {n}", inputs={"query": s["question"], "filter": s["filter"]},
                  outputs={"found": s["found"]}, attributes={"filter_reason": s["filter_reason"]})
            for n, s in enumerate(split.get("steps") or [], start=1)]


def _stage(inputs: dict, outputs: object, reason: str | None = None, **more) -> dict:
    """A stage's fields. `reason` is why it decided what it did, and its error when it says the call failed."""
    return {"inputs": inputs, "outputs": outputs, "attributes": {"reason": reason}, "error": _fallback(reason), **more}


def _describe(name: str, r: dict) -> dict:
    """What one stage was given and what it made of it, as `Stage` fields."""
    asked, searched, split = r["question"], r.get("search_query"), r.get("split") or {}
    contexts = r.get("contexts") or []
    if name == "classify":
        return _stage({"question": asked}, {"intent": r["intent"], "method": r["intent_method"], "route": r["route"]},
                      r["intent_reason"])
    if name == "rewrite":
        return _stage({"question": asked}, {"search_query": searched}, r["rewrite_reason"])
    if name == "facets":
        return _stage({"question": searched}, {"facets": r["facets"], "filter": r["filter"]}, r["facets_reason"],
                      attributes={"reason": r["facets_reason"], "filter_reason": r["filter_reason"]})
    if name == "expand":
        return _stage({"question": searched}, {"queries": r.get("search_queries")}, r.get("expansion_reason"))
    if name == "hyde":          # records from before 8.3 do not say why there is no passage
        return _stage({"question": searched}, {"passage": r.get("hypothetical")}, r.get("hypothetical_reason"))
    if name == "decompose":
        why = split.get("reason")
        return _stage({"question": searched, "why": split.get("why")}, split.get("plan"), why,
                      error=why if why and "planning call failed" in why else None)
    if name == "retrieve":
        passages = _passages(contexts, facts=False)
        return _stage({"query": searched, "filter": r["filter"], "more_queries": r.get("search_queries"),
                       "hyde_passage": r.get("hypothetical")}, passages,
                      attributes={"passages": len(passages)}, steps=_split_steps(split) if r["route"] == "decompose" else [])
    if name == "facts":
        found = _passages(contexts, facts=True)
        return _stage({"query": searched, "filter": r["filter"]}, found,
                      attributes={"facts": len(found)}, error=FACTS_FAILED if FACTS_FAILED in (r.get("notes") or []) else None)
    if name == "sort":
        done = r.get("sorting") or {}
        return _stage({"question": searched, "read": done.get("read")},
                      {"groups": done.get("groups"), "given": [c["chunk_id"] for c in contexts]}, done.get("reason"))
    if name == "figures":
        return _stage({"calculations": (split.get("plan") or {}).get("calculations")},
                      {"figures": split.get("figures"), "worked": split.get("worked")}, split.get("figures_reason"))
    if name == "calculate":
        return _stage({"question": asked}, {"answer": r["response"]})
    if name == "answer":
        worked = [w["line"] for w in split.get("worked") or [] if w["line"]]
        return _stage({"question": asked, "excerpts": len(contexts), "worked": worked}, r.get("answer") or {"response": r["response"]},
                      error="no reply fitted the answer's schema, even when asked again" if r.get("answer") is None else None)
    if name == "verdict":
        verdict, checker = r.get("verdict") or {}, r.get("checker_reason")
        return _stage({"claims": len((r.get("answer") or {}).get("claims") or [])}, verdict or None,
                      attributes={"checker": checker}, error=_fallback(checker) or verdict.get("reason") or None)
    return {}


def _calls(record: dict, stage: str) -> dict:
    """The stage's model calls, as span attributes. Empty when it made none."""
    calls = [u for u in record.get("usage") or [] if SPAN_OF_CALL.get(u.get("stage"), u.get("stage")) == stage]
    invalid = [e for e in record.get("invalid") or [] if SPAN_OF_CALL.get(e.get("stage"), e.get("stage")) == stage]
    out: dict = {}
    if calls:
        given, written = (sum(u.get(k) or 0 for u in calls) for k in ("prompt_tokens", "completion_tokens"))
        costs = [pricing.call_cost(u) for u in calls]
        out = {"calls": calls, "model": calls[-1].get("model"), "host": calls[-1].get("host"),
               "cost_usd": None if None in costs else sum(costs),
               "mlflow.chat.tokenUsage": {"input_tokens": given, "output_tokens": written,
                                          "total_tokens": given + written}}
    if invalid:
        out["invalid_replies"] = invalid
    return out


def _begins(record: dict) -> dict[str, int]:
    """When each stage began, in epoch nanoseconds. A record from before 8.3 only says how long each took, so
    its stages are laid end to end, finishing when it was answered: the lengths are measured, the gaps lost."""
    timings, starts = record.get("timings") or {}, record.get("starts") or {}
    if starts:
        return {name: starts[name] for name in timings}
    answered = record.get("answered_at")
    end = datetime.fromisoformat(answered).timestamp() if answered else 0.0
    at, out = int((end - sum(timings.values())) * 1e9), {}
    for name, seconds in timings.items():
        out[name] = at
        at += int(seconds * 1e9)
    return out


def stages(record: dict) -> list[Stage]:
    """The stages a question went through, in order, from its record (`QueryTrace.record`)."""
    begins, raised = _begins(record), record.get("errors") or {}
    out = []
    for name, seconds in (record.get("timings") or {}).items():
        said = _describe(name, record)
        said["attributes"] = {**{k: v for k, v in said.get("attributes", {}).items() if v is not None},
                              **_calls(record, name)}
        said["error"] = raised.get(name) or said.get("error")
        out.append(Stage(name, seconds, begins[name], **said))
    by_name = {s.name: s for s in out}
    for guard, did in guarded(record).items() if out else ():
        at = by_name.get(GUARDED_STAGE[guard], out[-1]) if guard in GUARDED_STAGE else out[0]
        at.steps.append(Stage(f"guard:{guard}", outputs={"did": did}))
    return out


def suspect(record: dict) -> tuple[str, str] | None:
    """Where to look first when an answer is bad, as (stage, why), or None when nothing in the record says.

    This is without a reference answer, so it only knows what the pipeline knew: a stage that failed, a refusal
    a guard caused, a question declined before the answer, or an answer its own verdict objects to. The evaluation, which has the golden
    spans, says more (`evaluation.tracking.failing_stage`).
    """
    ran = stages(record)
    raised = record.get("errors") or {}
    for s in sorted(ran, key=lambda s: s.name not in raised):      # one that raised, before one that fell back
        if s.error:
            return s.name, s.error
    if blocked := refused_by_guard(record):
        return blocked
    if record.get("declined") and ran and "answer" not in record["timings"]:
        why = "; ".join(record.get("notes") or []) or "declined before the answer"
        return ran[-1].name, why
    verdict = record.get("verdict") or {}
    marked = [c for c in verdict.get("claims", []) if c["status"] == "unsupported"]
    if marked:
        return "answer", "; ".join(f"claim {c['n']}: {', '.join(c['reasons'])}" for c in marked)
    return None


# --- Writing it to MLflow ----------------------------------------------------------------

@lru_cache(maxsize=1)
def mlflow():
    """MLflow, imported when first needed (it takes seconds) and pointed at the project's own store."""
    # MLflow reports usage to its makers unless told not to; nothing about this project is sent anywhere.
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Written before `export` returns, so a script that ends right after loses nothing.
    os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    import mlflow as module

    logging.getLogger("mlflow.store.db.utils").setLevel(logging.WARNING)      # its table-creation notes
    if config.MLFLOW_URI.startswith("sqlite:///"):
        config.MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    module.set_tracking_uri(config.MLFLOW_URI)
    return module


@lru_cache(maxsize=None)
def experiment(name: str) -> str:
    """The experiment's id, made on first use."""
    client = mlflow().MlflowClient()
    found = client.get_experiment_by_name(name)
    if found is not None:
        return found.experiment_id
    local = config.MLFLOW_URI.startswith("sqlite:///")
    where = (config.MLFLOW_DIR / "artifacts" / name.replace("/", "-")).as_uri() if local else None
    return client.create_experiment(name, artifact_location=where)


def _write(stage: Stage, parent, default_ns: int) -> None:
    begin = stage.start_ns or default_ns
    span = mlflow().start_span_no_context(stage.name, span_type=stage.kind, parent_span=parent, inputs=stage.inputs,
                                          attributes=stage.attributes, start_time_ns=begin)
    for step in stage.steps:
        _write(step, span, begin)
    if stage.error:
        span.set_attribute("error", stage.error)
    span.end(outputs=stage.outputs, status="ERROR" if stage.error else "OK",
             end_time_ns=begin + int((stage.seconds or 0) * 1e9))


def export(record: dict, experiment_name: str = QUESTIONS, tags: dict[str, str] | None = None,
           failing: tuple[str, str] | None = None, attributes: dict | None = None, run_id: str | None = None) -> str:
    """Write one question's trace and return its id.

    `failing` is the stage a bad answer comes from and why; without one, `suspect` is asked. It is on the trace
    as the tags `failing_stage` and `failing_why`, so the traces list can be filtered by it, and on that stage's span.
    """
    ran = stages(record)
    failing = failing or suspect(record)
    if failing:
        for s in ran:
            if s.name == failing[0]:
                s.attributes["failing"] = failing[1]
                s.error = s.error or failing[1]
    tags = {**(tags or {}), "route": record.get("route") or "none",
            "verdict": (record.get("verdict") or {}).get("verdict") or "none",
            "guards": ",".join(sorted(guarded(record))) or "none"}
    if failing:
        tags |= {"failing_stage": failing[0], "failing_why": failing[1][:500]}
    measured = {k: record.get(k) for k in ("api_calls", "notes", "seconds", "after_seconds")}
    attributes = {"cost_usd": record.get("cost"), **measured, **(attributes or {})}
    root = mlflow().start_span_no_context(
        "question", span_type="CHAIN", inputs={"question": record["question"]}, tags=tags,
        attributes={k: v for k, v in attributes.items() if v is not None},
        experiment_id=experiment(experiment_name), start_time_ns=min((s.start_ns for s in ran), default=0) or None,
        metadata={"mlflow.sourceRun": run_id} if run_id else None)
    for s in ran:
        _write(s, root, s.start_ns)
    end = max((s.start_ns + int((s.seconds or 0) * 1e9) for s in ran), default=None)
    root.end(outputs={"response": record.get("response")}, status="ERROR" if failing else "OK", end_time_ns=end)
    return root.trace_id


_one_at_a_time = threading.Lock()


def log_question(trace, response: str | None) -> threading.Thread | None:
    """The app's hook, after a question is finished: its trace, written in the background. None when tracing is
    off. A failure to write is logged and goes no further."""
    if not config.TRACING or trace is None:
        return None

    def work() -> None:
        try:
            with _one_at_a_time:
                export(trace.record(response))
        except Exception:  # tracing never takes the app down
            log.warning("the question's trace could not be written", exc_info=True)

    thread = threading.Thread(target=work, name="tracing", daemon=True)
    thread.start()
    return thread
