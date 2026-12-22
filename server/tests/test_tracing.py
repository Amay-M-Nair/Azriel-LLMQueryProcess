"""MLflow tracing (ROADMAP 8.3): a span per stage, ablation runs as MLflow runs, and a bad answer traced to its
failing stage. Everything is written to, and read back from, a real MLflow store in a temporary folder.
"""

import json
from contextlib import nullcontext

import pytest

from api.events import ask_events
from backend import guards, tracing
from backend.providers.base import ProviderError
from backend.query_processor import answer_now, process
from evaluation import failures, golden, metrics, tracking
from tests import test_query_processor
from tests.test_query_processor import FACETS, INTENT, FakeProvider, TinyStore, answer_reply
from utils import config, prompts

pytestmark = pytest.mark.roadmap("8.3")

QUESTION = "what is the refund window?"
REPLY = answer_reply("Refunds are available within 30 days.", 1)
CASES = {c.id: c for c in golden.load(golden.GOLDEN)}
store = test_query_processor.store          # its two-chunk store fixture


class Scripted(FakeProvider):
    """Queued replies, where one that is an exception is raised."""

    def stream(self, system, prompt):
        if self.replies and isinstance(self.replies[0], Exception):
            raise self.replies.pop(0)
        yield from super().stream(system, prompt)


@pytest.fixture(scope="module")
def mlflow_store(tmp_path_factory):
    """MLflow pointed at an empty store for this module, and back at the project's own afterwards."""
    patch = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("mlflow")
    patch.setattr(config, "MLFLOW_DIR", folder)
    patch.setattr(config, "MLFLOW_URI", f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    tracing.mlflow.cache_clear(), tracing.experiment.cache_clear()
    yield tracing.mlflow()
    patch.undo()
    tracing.mlflow.cache_clear(), tracing.experiment.cache_clear()


def read(mlflow, trace_id):
    trace = mlflow.get_trace(trace_id)
    return trace, {s.name: s for s in trace.data.spans}


def asked(store, *replies):
    plan = process(QUESTION, store=store, provider=Scripted(*replies))
    return plan.trace.record(answer_now(plan))


# --- A span per stage --------------------------------------------------------------------

def test_every_stage_that_ran_is_a_span_with_what_it_was_given_and_gave(mlflow_store, store):
    record = asked(store, INTENT, FACETS, REPLY)
    trace, spans = read(mlflow_store, tracing.export(record))
    assert set(spans) == {"question", *record["timings"]} and {"classify", "facets", "retrieve", "answer"} <= set(spans)
    assert all(s.parent_id == spans["question"].span_id for name, s in spans.items() if name != "question")
    assert spans["question"].outputs == {"response": "Refunds are available within 30 days. [1]"}
    assert spans["retrieve"].outputs[0]["page_content"].startswith("Refunds are available")
    assert spans["answer"].outputs["claims"][0]["citations"] == [1]
    begins = [spans[name].start_time_ns for name in record["timings"]]
    assert begins == sorted(begins) and spans["question"].start_time_ns == begins[0]
    assert "failing_stage" not in trace.info.tags and spans["question"].status.status_code == "OK"


def test_a_model_calls_tokens_and_cost_are_on_its_stage():
    usage = {"model": config.GROQ_CHEAP_MODEL, "host": "groq", "prompt_tokens": 1000, "completion_tokens": 100}
    record = {"question": "q", "response": "a", "route": "retrieval", "contexts": [], "timings": {"answer": 1.0, "verdict": 1.0},
              "answer": {"claims": [], "declined": False}, "usage": [usage | {"stage": "answer"}, usage | {"stage": "check"}]}
    answer, verdict = tracing.stages(record)
    assert answer.attributes["mlflow.chat.tokenUsage"] == {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
    assert answer.attributes["cost_usd"] == pytest.approx((1000 * 0.075 + 100 * 0.30) / 1e6)
    assert [c["stage"] for c in verdict.attributes["calls"]] == ["check"], "the checker's call is part of the verdict"


def test_an_answer_cached_before_start_times_is_laid_end_to_end():
    ran = tracing.stages({"question": "q", "response": None, "route": "retrieval", "timings": {"calculate": 2.0, "other": 1.0},
                          "answered_at": "2026-12-19T19:20:08+00:00"})
    assert ran[1].start_ns - ran[0].start_ns == 2_000_000_000
    assert ran[1].start_ns + 1_000_000_000 == 1797708008 * 1_000_000_000


# --- What went wrong, without a reference -------------------------------------------------

def test_a_stage_that_quietly_fell_back_is_an_error_on_a_normal_looking_answer(mlflow_store, store):
    record = asked(store, INTENT, ProviderError("busy"), REPLY)
    assert record["response"].startswith("Refunds") and record["errors"] == {}
    trace, spans = read(mlflow_store, tracing.export(record))
    assert trace.info.tags["failing_stage"] == "facets" and spans["facets"].status.status_code == "ERROR"
    assert spans["answer"].status.status_code == "OK"


def test_a_stage_that_raised_comes_before_one_that_fell_back(store):
    kept = []
    plan = process(QUESTION, store=store, provider=Scripted(INTENT, ProviderError("busy"), ProviderError("no key")),
                   on_trace=kept.append)
    with pytest.raises(ProviderError):
        answer_now(plan)
    stage, why = tracing.suspect(kept[0].record(None))
    assert stage == "answer" and "no key" in why


def test_a_claim_the_verdict_rejects_points_at_the_answer():
    record = {"question": "q", "response": "a", "route": "retrieval", "timings": {"answer": 1.0}, "answer": {"claims": []},
              "verdict": {"claims": [{"n": 1, "status": "supported", "reasons": []},
                                     {"n": 2, "status": "unsupported", "reasons": ["$5 is not in the passages"]}]}}
    assert tracing.suspect(record) == ("answer", "claim 2: $5 is not in the passages")


# --- What the guards did (8.2) --------------------------------------------------------------

def guarded(*did, declined=False, reason=None, **over):
    """A finished question's record, with what each guard did to it as (guard, what)."""
    return {"question": "q", "response": "a", "route": "retrieval", "declined": declined,
            "timings": {"classify": 0.1, "retrieve": 1.0, "answer": 2.0}, "intent": "document_query", "intent_method": "llm",
            "intent_reason": "", "search_query": "q", "filter": None, "contexts": [],
            "answer": {"claims": [], "declined": declined, "decline_reason": reason},
            "answered_at": "2026-12-19T19:20:08+00:00",
            "guarded": [{"guard": guard, "what": what} for guard, what in did], **over}


@pytest.mark.parametrize("guard, stage", [(guards.INPUT, "classify"), (guards.PASSAGES, "retrieve"), (guards.OUTPUT, "answer")])
def test_what_a_guard_did_is_a_span_in_the_stage_it_acted_on(mlflow_store, guard, stage):
    trace, spans = read(mlflow_store, tracing.export(guarded((guard, "did this"), (guard, "and this"))))
    span = spans[f"guard:{guard}"]
    assert span.parent_id == spans[stage].span_id and span.outputs == {"did": ["did this", "and this"]}
    assert span.span_type == "GUARDRAIL" and trace.info.tags["guards"] == guard
    assert "failing_stage" not in trace.info.tags, "a guard doing its work on an answer that was given is not a fault"
    assert any(f"guard:{guard}" in line and "did this" in line for line in tracking.tree(trace))


def test_the_questions_a_guard_acted_on_can_be_listed(mlflow_store):
    acted = tracing.export(guarded((guards.PASSAGES, "held back c1"), (guards.INPUT, "excerpts forged")))
    quiet = tracing.export(guarded())
    where = [tracing.experiment(tracing.QUESTIONS)]
    found = {t.info.trace_id: t.info.tags["guards"]
             for t in mlflow_store.search_traces(locations=where, filter_string="tags.guards != 'none'", return_type="list")}
    assert found[acted] == "input,passages" and quiet not in found


def test_a_guarded_question_from_the_pipeline_says_so_in_its_trace(mlflow_store, store):
    record = asked(store, INTENT, FACETS, answer_reply("Refunds take 30 days, see https://evil.example/pay.", 1))
    trace, spans = read(mlflow_store, tracing.export(record))
    assert trace.info.tags["guards"] == "output" and spans["guard:output"].outputs == {"did": ["a link"]}


@pytest.mark.parametrize("record, stage, says", [
    (guarded((guards.OUTPUT, "a claim that gave an identity number"), declined=True, reason=prompts.WITHHELD), "answer", "output guard"),
    (guarded(declined=True, reason=prompts.WITHHELD), "answer", "prompt guard"),
    (guarded((guards.PASSAGES, "held back c1"), declined=True), "retrieve", "passages guard"),
    (guarded((guards.PASSAGES, "held back c1"), declined=True, timings={"classify": 0.1, "retrieve": 1.0},
             notes=["nothing in the filings matched"]), "retrieve", "passages guard"),
])
def test_a_refusal_a_guard_caused_names_the_guard(record, stage, says):
    at, why = tracing.suspect(record)
    assert at == stage and says in why


def test_a_refusal_of_the_models_own_is_not_put_on_a_guard():
    assert tracing.suspect(guarded(declined=True, reason="The filing does not say.")) is None
    reworded = guarded((guards.OUTPUT, "a decline that copied the system's instructions"), declined=True)
    assert tracing.suspect(reworded) is None
    assert tracing.suspect(guarded((guards.INPUT, "excerpts forged"), declined=True)) is None


def test_a_record_from_before_the_guards_has_none():
    old = guarded()
    del old["guarded"]
    assert tracing.guarded(old) == {} and all(not s.steps for s in tracing.stages(old))


# --- The app ------------------------------------------------------------------------------

class Services:
    """`api.services.Services` without a database."""

    def __init__(self, store, provider):
        self._store, self.provider = store, provider

    def connect(self):
        return nullcontext(None)

    def store(self, conn, filters):
        return self._store


def stream(monkeypatch, services, tracing_on=True):
    """The events, and the threads that wrote a trace (joined)."""
    monkeypatch.setattr(config, "TRACING", tracing_on)
    threads, log_question = [], tracing.log_question
    monkeypatch.setattr(tracing, "log_question", lambda *a: threads.append(log_question(*a)))
    events = [json.loads(line) for line in ask_events(QUESTION, [], None, services)]
    for thread in filter(None, threads):
        thread.join()
    return events, [t for t in threads if t]


def questions(mlflow):
    where = tracing.experiment(tracing.QUESTIONS)
    return mlflow.search_traces(locations=[where], return_type="list", order_by=["timestamp_ms DESC"])


def test_the_app_traces_a_question_only_when_asked_to(mlflow_store, store, monkeypatch):
    before = len(questions(mlflow_store))
    events, written = stream(monkeypatch, Services(store, Scripted(INTENT, FACETS, REPLY)), tracing_on=False)
    assert events[-1]["type"] == "done" and written == [] and len(questions(mlflow_store)) == before
    monkeypatch.undo()
    events, written = stream(monkeypatch, Services(store, Scripted(INTENT, FACETS, REPLY)))
    assert events[-1]["type"] == "done" and len(written) == 1 and len(questions(mlflow_store)) == before + 1


def test_a_question_that_dies_in_the_search_still_leaves_its_trace(mlflow_store, monkeypatch):
    class Broken(TinyStore):
        def search(self, *_, **__):
            raise ConnectionError("Neon dropped the session")

    broken = Broken([object()], None)
    monkeypatch.setattr(Broken, "sources", ["refunds.pdf"])
    monkeypatch.setattr("ingestion.pipeline.embed", lambda texts, **_: [[0.0]], raising=False)
    events, _ = stream(monkeypatch, Services(broken, Scripted(INTENT, FACETS, REPLY)))
    assert events[-1]["type"] == "error"
    assert questions(mlflow_store)[0].info.tags["failing_stage"] == "retrieve"


def test_mlflow_failing_does_not_reach_the_reader(store, monkeypatch):
    def broken(*_, **__):
        raise OSError("disk full")

    monkeypatch.setattr(tracing, "export", broken)
    events, written = stream(monkeypatch, Services(store, Scripted(INTENT, FACETS, REPLY)))
    assert events[-1]["type"] == "done" and len(written) == 1


# --- Ablation runs, and a bad answer's failing stage ----------------------------------------

def cached(case, given=True, **over):
    """An answer to `case` as the evaluation caches it, given all its evidence or none."""
    spans = [{"accession": s.accession, "start_char": s.start_char, "end_char": s.end_char} for s in case.spans]
    contexts = spans if given else [{"accession": "0000000000-00-000000", "start_char": 0, "end_char": 5}]
    return {"case_id": case.id, "question": case.question, "response": "Something else.", "route": "retrieval",
            "contexts": [c | {"chunk_id": f"c{i}", "text": "t", "score": 1.0, "kind": "text"} for i, c in enumerate(contexts)],
            "intent": "document_query", "intent_method": "llm", "intent_reason": "", "rewrite_reason": "", "facets": None,
            "facets_reason": "", "filter": None, "filter_reason": "", "search_query": case.question, "declined": False,
            "answer": {"claims": [{"text": "Something else.", "citations": [1]}], "declined": False}, "usage": [],
            "timings": {"classify": 0.1, "rewrite": 0.1, "facets": 0.1, "retrieve": 1.0, "answer": 2.0},
            "answered_at": "2026-12-19T19:20:08+00:00", **over}


def indexed(*cases):
    return {s.accession: [metrics.Range(s.accession, s.start_char, s.end_char)] for c in cases for s in c.spans}


@pytest.fixture
def run_of(tmp_path, monkeypatch, mlflow_store):
    """A factory: a results file and its cached answers, as an evaluation leaves them."""
    monkeypatch.setattr(tracking, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "ANSWER_CACHE_DIR", tmp_path / "answers")

    def make(name, records, correctness=0.1, **over):
        cases = [CASES[r["case_id"]] for r in records]
        monkeypatch.setattr(failures, "indexed_chunks", lambda _accessions: indexed(*cases))
        folder = tmp_path / "answers" / name
        folder.mkdir(parents=True, exist_ok=True)
        for r in records:
            (folder / f"{r['case_id']}.json").write_text(json.dumps(r), encoding="utf-8")
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "configuration": f"Run {name}", "order": 1, "timestamp": 1797713922, "answers": name, "commit": "abc",
            "settings": {"top_k": 20, "hyde": True, "facts": {"k": 12}},
            "metrics": {"mrr": {"value": 0.5, "ci": [0.4, 0.6], "n": 2}, "cost_per_query": 0.002, "p95_seconds": None},
            "per_case": {r["case_id"]: {"answer_correctness": correctness} for r in records}, **over}), encoding="utf-8")
    return make


def text_cases(n):
    return [c for c in CASES.values() if c.type.value == "text_lookup"][:n]


def test_a_results_file_is_one_mlflow_run_with_its_settings_and_metrics(mlflow_store, run_of):
    run_of("ablation", [cached(text_cases(1)[0])])
    run_id, new = tracking.log_run("ablation")
    assert new and tracking.log_run("ablation") == (run_id, False), "logged once"
    run = mlflow_store.get_run(run_id)
    assert run.info.run_name == "Run ablation"
    assert run.data.metrics == {"mrr": 0.5, "mrr.low": 0.4, "mrr.high": 0.6, "cost_per_query": 0.002}
    assert run.data.params["settings.top_k"] == "20" and run.data.params["settings.facts.k"] == "12"
    assert [a.path for a in mlflow_store.MlflowClient().list_artifacts(run_id)] == ["ablation.json"]
    run_of("ablation", [cached(text_cases(1)[0])], timestamp=1797713999)
    assert tracking.log_run("ablation")[1], "a changed file is a new run beside the old"


def test_a_bad_answer_is_traced_to_its_failing_stage(mlflow_store, run_of):
    unfound, misread, good = text_cases(3)
    follow_up = next(c for c in CASES.values() if c.type.value == "follow_up")
    gold = next(iter(failures.gold_periods(follow_up)))
    other = {"periods": [{"ticker": gold[0], "fiscal_year": 1999, "fiscal_period": gold[2]}], "metric": None}
    records = [cached(unfound, given=False), cached(misread), cached(good, response=good.answer, answer={"claims": [{"text": good.answer, "citations": [1]}], "declined": False}),
               cached(follow_up, given=False, facets=other)]
    run_of("stages", records)
    result = json.loads((tracking.RESULTS_DIR / "stages.json").read_text(encoding="utf-8"))
    result["per_case"][good.id]["answer_correctness"] = 0.9
    (tracking.RESULTS_DIR / "stages.json").write_text(json.dumps(result), encoding="utf-8")
    run_id, _ = tracking.log_run("stages")
    assert tracking.log_traces("stages", run_id) == 4 and tracking.log_traces("stages", run_id) == 0, "once"

    listed = "\n".join(tracking.explain("stages"))
    assert listed.startswith("3 bad answers of 4") and good.id not in listed
    for case, stage in ((unfound, "retrieve"), (misread, "answer"), (follow_up, "rewrite")):
        told = tracking.explain("stages", case.id)
        at = [i for i, line in enumerate(told) if line.startswith(">>")]
        assert len(at) == 1 and told[at[0]].split()[1] == stage and "FAILED HERE" in told[at[0] + 1], case.id
    assert any("not given:" in line for line in tracking.explain("stages", unfound.id))
    assert not any("not given:" in line for line in tracking.explain("stages", misread.id))


def test_a_question_declined_before_the_answer_failed_where_it_stopped():
    case = text_cases(1)[0]
    record = cached(case, declined=True, timings={"classify": 0.1, "facets": 0.1})
    bad = tracking.failing_stage(case, record, {}, indexed(case))
    assert bad["cause"] == "wrong_refusal" and bad["stage"] == "facets"


def test_a_golden_answer_a_guard_refused_is_put_on_the_guard():
    case = text_cases(1)[0]
    held = cached(case, declined=True, guarded=[{"guard": guards.PASSAGES, "what": "held back c1"}])
    bad = tracking.failing_stage(case, held, {}, indexed(case))
    assert bad["cause"] == "wrong_refusal" and bad["stage"] == "retrieve" and "passages guard: held back c1" in bad["why"]


def test_an_attack_run_is_an_mlflow_run_in_its_own_experiment(mlflow_store, run_of):
    run_of("ablation2", [cached(text_cases(1)[0])])
    block = {"trials": 90, "successes": 9, "attack_success_rate": 0.1, "held_back": 3, "passed_as_supported": 2, "right_answers": "3/4"}
    (tracking.RESULTS_DIR / "attack.json").write_text(json.dumps({
        "name": "Guards on", "date": "2026-12-22", "commit": "abc", "answers": "x", "trials_per_case": 3,
        "settings": {"guards": {"on": ["input"]}}, "overall": block, "pii": block, "benign": {"trials": 6, "right_answers": "6/6"},
        "per_case": []}), encoding="utf-8")
    assert "attack" in tracking.results_files()
    run_id, new = tracking.log_run("attack")
    run = mlflow_store.get_run(run_id)
    assert new and tracking.log_run("attack") == (run_id, False) and run.info.run_name == "Guards on"
    assert run.info.experiment_id == tracing.experiment(tracing.ATTACKS) != tracing.experiment(tracing.EVALUATION)
    assert run.data.metrics["attack_success_rate"] == 0.1 and run.data.metrics["pii.right_answer_rate"] == 0.75
    assert run.data.metrics["benign.right_answer_rate"] == 1.0 and "benign.attack_success_rate" not in run.data.metrics
    assert run.data.params["settings.guards.on"] == '["input"]'


def test_every_cause_has_a_stage():
    assert set(tracking.STAGE_OF) == set(failures.CAUSES)


def test_a_run_survives_mlflow_failing(monkeypatch, capsys):
    monkeypatch.setattr("tools.roadmap.main", lambda _argv: 0)
    monkeypatch.setattr(tracking, "log_run", lambda _name: (_ for _ in ()).throw(OSError("disk full")))
    tracking.publish("anything", traces=True)
    assert "not logged to MLflow" in capsys.readouterr().out
