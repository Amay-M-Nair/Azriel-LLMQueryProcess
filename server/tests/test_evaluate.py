"""The golden-set run that writes a Results row (ROADMAP 1.8).

Offline tests build the row from hand-made answers and grades. The last test
reads evaluation/results/baseline.json, written by  python -m evaluation.evaluate:
the "done when" is the Baseline row filled, with confidence intervals.
"""

import json

import pytest

from evaluation import evaluate, golden
from tools import roadmap
from utils import config

pytestmark = pytest.mark.roadmap("1.8")

ACC = "0001234567-26-000001"


def case(id="nwnd-sales", type="table_lookup", spans=((100, 200),)):
    return golden.GoldenCase.model_validate({
        "id": id, "type": type, "question": "What were Northwind's net sales in 2026?",
        "answer": "$1,000 million." if spans else "The filings do not say.",
        "spans": [{"accession": ACC, "start_char": s, "end_char": e, "quote": "x" * (e - s)} for s, e in spans],
        "about": [{"ticker": "NWND", "fiscal_year": 2026, "fiscal_period": "FY"}],
    })


def ctx(start, end, accession=ACC):
    return {"accession": accession, "start_char": start, "end_char": end, "text": "t"}


def record(contexts, route="retrieval", seconds=2.0, cost=0.0004):
    return {"route": route, "contexts": contexts, "search_query": "q", "seconds": seconds, "cost": cost,
            "usage": [{"stage": "answer", "model": config.GROQ_MODEL}],
            "tokens": {"prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 10, "reasoning_tokens": 5}}


def test_recall_at_5_is_what_the_model_saw_and_the_rest_come_from_the_top_10():
    seen = [ctx(0, 50), ctx(500, 600)]                          # the answer model missed the span
    deep = [ctx(0, 50), ctx(500, 600), ctx(110, 190)]           # the top 10 has it at rank 3
    s = evaluate.retrieval_scores(case(), record(seen), deep)
    assert s["recall_at_5"] == 0.0
    assert s["recall_at_10"] == 1.0 and s["reciprocal_rank"] == pytest.approx(1 / 3)


def test_an_unlocated_chunk_keeps_its_rank_as_a_miss():
    deep = [{"accession": ACC, "start_char": -1, "end_char": -1}, ctx(100, 200)]
    s = evaluate.retrieval_scores(case(), record([]), deep)
    assert s["reciprocal_rank"] == 0.5, "the hit is at rank 2, not promoted to 1"


def test_no_retrieval_scores_zero_rather_than_disappearing():
    assert evaluate.deep_contexts(store=None, record=record([], route="clarify")) == []
    s = evaluate.retrieval_scores(case(), record([], route="clarify"), [])
    assert s["recall_at_5"] == 0.0 and s["recall_at_10"] == 0.0


def test_a_run_that_lost_its_network_does_not_search_again_for_what_it_had(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(evaluate, "deep_contexts", lambda store, rec, k=evaluate.DEEP_K: asked.append(k) or [ctx(0, k)])
    first = evaluate.searches_of(None, "a", record([ctx(0, 50)]), tmp_path)
    assert first == ([ctx(0, 10)], [ctx(0, 20)]) and asked == [10, 20]
    assert evaluate.searches_of(None, "a", record([ctx(0, 50)]), tmp_path) == first and asked == [10, 20]

    other = {**record([ctx(0, 50)]), "search_query": "another search"}
    evaluate.searches_of(None, "a", other, tmp_path)
    assert asked == [10, 20, 10, 20], "a record that asks for another search is not scored on the saved one"


def test_a_search_that_fails_halfway_saves_nothing(monkeypatch, tmp_path):
    def drops(store, rec, k=evaluate.DEEP_K):
        if k == evaluate.WIDE_K:
            raise ConnectionError("the network went")
        return [ctx(0, k)]
    monkeypatch.setattr(evaluate, "deep_contexts", drops)
    with pytest.raises(ConnectionError):
        evaluate.searches_of(None, "a", record([ctx(0, 50)]), tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_row_has_every_column_with_intervals_and_leaves_refusals_out():
    cases = [case("a"), case("b", spans=((300, 400),)), case("no", type="unanswerable", spans=())]
    records = {"a": record([ctx(100, 200)], seconds=1.0), "b": record([ctx(0, 10)], seconds=3.0),
               "no": record([], route="retrieval", seconds=2.0)}
    retrieval = {c.id: evaluate.retrieval_scores(c, records[c.id], records[c.id]["contexts"]) for c in cases[:2]}
    grades = {"a": {m: 1.0 for m in evaluate.judge.METRICS}, "b": {m: 0.0 for m in evaluate.judge.METRICS}}
    result = evaluate.build_result("Baseline (current pipeline)", 0, cases, records, retrieval, grades,
                                   "judge-x", {"version": 1}, "abc")
    m = result["metrics"]
    for key in ("recall_at_5", "mrr", "ndcg_at_10", "faithfulness", "answer_correctness"):
        assert set(m[key]) == {"value", "ci", "n"} and m[key]["n"] == 2, key
    assert m["recall_at_5"]["value"] == 0.5
    assert m["cost_per_query"] == pytest.approx(0.0004) and m["p95_seconds"] == pytest.approx(2.9)
    assert result["questions"] == {"all": 3, "answerable": 2, "judged": 2}
    assert result["by_type"]["table_lookup"]["n"] == 2
    row = roadmap.render_results([result])
    assert "Baseline (current pipeline)" in row and "0.500 [" in row and "$0.0004" in row


def test_a_missing_grade_is_left_out_and_counted():
    v = evaluate.with_ci([1.0, None, 0.0])
    assert v["value"] == 0.5 and v["n"] == 2


def test_the_baseline_row_is_filled_with_confidence_intervals():
    path = evaluate.RESULTS_DIR / "baseline.json"
    if not path.exists():
        pytest.skip("no baseline run yet: run  python -m evaluation.evaluate  (from server/)")
    result = json.loads(path.read_text(encoding="utf-8"))
    m = result["metrics"]
    for key in ("recall_at_5", "mrr", "ndcg_at_10", "faithfulness"):
        assert m[key]["ci"][0] <= m[key]["value"] <= m[key]["ci"][1], key
    assert m["cost_per_query"] is not None and m["p95_seconds"] is not None
    assert result["questions"]["judged"] == result["questions"]["answerable"], "every answerable case graded"


def test_a_rate_limit_is_waited_out_and_other_errors_are_not(monkeypatch, tmp_path):
    from backend.providers.base import ProviderError

    replies = [ProviderError("Groq rate limit reached on: x"), {"ok": True}]

    def fake_answer(case, store, answer_dir):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    waited = []
    monkeypatch.setattr(evaluate.answers, "answer", fake_answer)
    assert evaluate.answer_one(case(), None, tmp_path, sleep=waited.append) == {"ok": True}
    assert waited == [evaluate.RATE_LIMIT_WAIT]

    monkeypatch.setattr(evaluate.answers, "answer",
                        lambda *a: (_ for _ in ()).throw(ProviderError("Groq rejected the API key")))
    with pytest.raises(ProviderError):
        evaluate.answer_one(case(), None, tmp_path, sleep=waited.append)


def test_an_answer_whose_classifier_quietly_failed_is_made_again(monkeypatch, tmp_path):
    bad = {"intent_reason": "classifier call failed: Groq rate limit reached", "rewrite_reason": None}
    good = {"intent_reason": "the model said so", "rewrite_reason": "rewritten by the model"}
    replies = [bad, good]
    (tmp_path / "nwnd-sales.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evaluate.answers, "answer", lambda *a: replies.pop(0))
    waited = []
    assert evaluate.answer_one(case(), None, tmp_path, sleep=waited.append) is good
    assert waited == [evaluate.RATE_LIMIT_WAIT]
    assert not (tmp_path / "nwnd-sales.json").exists(), "the degraded answer was thrown away"
    assert evaluate.degraded({"rewrite_reason": "rewrite call failed"})
    assert evaluate.degraded({"intent_reason": "classifier did not return usable JSON"}) is None, \
        "a bad reply is the pipeline's own behaviour, not a degraded run"


def test_a_case_with_a_judge_error_does_not_count_as_judged():
    cases = [case("a")]
    records = {"a": record([ctx(100, 200)])}
    retrieval = {"a": evaluate.retrieval_scores(cases[0], records["a"], records["a"]["contexts"])}
    grades = {"a": {m: 1.0 for m in evaluate.judge.METRICS} | {"faithfulness": None}}
    result = evaluate.build_result("x", 0, cases, records, retrieval, grades, "j", {"version": 1}, "abc",
                                   [{"case_id": "a", "metric": "faithfulness", "error": "boom"}])
    assert result["questions"]["judged"] == 0 and result["judge_errors"][0]["error"] == "boom"


@pytest.mark.roadmap("3.3")
def test_invalid_replies_are_counted_not_made_again():
    """3.3's done-when reads these counts; an invalid reply is measured, never thrown away."""
    from evaluation import answers

    def answered(invalid=(), declined=False, stages=("classify", "answer")):
        return {**record([]), "invalid": list(invalid), "declined": declined,
                "usage": [{"stage": s, "model": config.GROQ_MODEL} for s in stages]}

    recovered = {"stage": "answer", "schema": "Answer", "retried": True, "error": "x"}
    lost = {"stage": "classify", "schema": "IntentResult", "retried": False, "error": "y"}
    records = [answered(), answered([recovered], stages=("answer", "answer")),
               answered([lost, dict(lost, retried=True)], declined=True, stages=("classify", "classify", "answer"))]
    s = answers.structured_summary(records)
    assert s["invalid_replies"] == 3 and s["unrecovered"] == 1 and s["questions_with_invalid"] == 2
    assert s["calls"] == 7 and s["invalid_rate"] == pytest.approx(3 / 7)
    assert s["invalid_by_stage"] == {"answer": 1, "classify": 2} and s["declined"] == 1
    assert answers.structured_summary([{"usage": []}])["invalid_rate"] == 0.0, "records from before 3.3"
    assert evaluate.degraded({"intent_reason": "classifier reply did not validate: ..."}) is None
    assert evaluate.degraded({"rewrite_reason": "the rewrite did not validate"}) is None


def test_a_run_counts_the_answers_each_host_wrote():
    """NEO D10: answers Groq could not serve come from Bedrock, and the row says how many."""
    def rec(*calls):
        return {"usage": [{"stage": stage, **({"host": host} if host else {})} for stage, host in calls]}

    records = {
        "a": rec(("classify", "groq"), ("answer", "groq")),
        "b": rec(("answer", "bedrock")),
        "c": rec(("answer", "groq"), ("answer", "bedrock")),   # a 3.3 retry: the last call wrote it
        "d": rec(("answer", None)),                            # before D10: no host, so Groq
        "e": rec(("classify", "groq")),                        # a chat reply: no answer call
    }
    assert evaluate.answer_hosts(records) == {"groq": 2, "bedrock": 2}


# --- NEO R1, R2 and R5 (2026-12-08) -------------------------------------------------------

def test_recall_at_20_comes_from_its_own_top_20_and_leaves_the_top_10_alone():
    deep = [ctx(0, 50)] * 10
    wide = deep + [ctx(110, 190)]                                # the span at rank 11
    s = evaluate.retrieval_scores(case(), record([]), deep, wide)
    assert s["recall_at_10"] == 0.0 and s["recall_at_20"] == 1.0
    assert "recall_at_20" not in evaluate.retrieval_scores(case(), record([]), deep)


def test_refusals_are_two_numbers_and_the_row_shows_both():
    cases = [case("a"), case("b", spans=((300, 400),)), case("no", type="unanswerable", spans=())]
    records = {"a": {**record([ctx(100, 200)]), "declined": False},
               "b": {**record([]), "declined": True},              # answerable, wrongly declined
               "no": {**record([]), "declined": True}}
    retrieval = {c.id: evaluate.retrieval_scores(c, records[c.id], []) for c in cases[:2]}
    result = evaluate.build_result("Row", 0, cases, records, retrieval, {}, None, {"version": 1}, "abc")
    m = result["metrics"]
    assert m["refusal_accuracy"]["value"] == 1.0 and m["wrong_refusal_rate"]["value"] == 0.5
    assert result["refusals"]["wrongly_declined"] == ["b"] and result["refusals"]["wrongly_answered"] == []
    assert "] · 50.0% of answerable declined |" in roadmap.render_results([result])


def test_figures_are_found_across_units_and_rounding():
    from evaluation import figures

    c = golden.GoldenCase.model_validate({
        "id": "x-growth", "type": "cross_period", "question": "How much did sales grow in fiscal 2026?",
        "answer": "By $14,143 million, about 13%: from $109,158 million to $123,301 million.",
        "calculation": "123,301 - 109,158 = 14,143; 14,143 / 109,158 = 13.0%",
        "spans": [{"accession": ACC, "start_char": 0, "end_char": 10, "quote": "x" * 10},
                  {"accession": ACC, "start_char": 20, "end_char": 30, "quote": "x" * 10}],
        "about": [{"ticker": "NWND", "fiscal_year": 2026, "fiscal_period": "FY"},
                  {"ticker": "NWND", "fiscal_year": 2025, "fiscal_period": "FY"}]})
    said = {"declined": False, "answer": {"claims": [
        {"text": "Sales rose $14.1 billion in fiscal 2026 (10-K), to $123.3 billion.", "citations": [1]}]}}
    s = figures.scores(c, said)
    assert s["multi_hop_pass"] == 1.0 and s["figure_recall"] == 0.5     # 14,143 and 123,301 of four
    assert figures.scores(c, {"declined": True})["multi_hop_pass"] == 0.0
    wrong = {"declined": False, "answer": {"claims": [{"text": "Sales rose $13.0 billion.", "citations": [1]}]}}
    assert figures.scores(c, wrong)["multi_hop_pass"] == 0.0
    assert figures.figures_in("the 10-K for fiscal 2026, on March 31 2026") == []
    assert not figures._same((5, 0), (5123, 0)), "a one-digit figure is never rescaled"
