"""The failure taxonomy (ROADMAP 5.5): every failed question tagged with its cause."""

from __future__ import annotations

import pytest

from evaluation import failures, golden, metrics

pytestmark = pytest.mark.roadmap("5.5")
CASES = {c.id: c for c in golden.load(golden.GOLDEN)}


def case(type_: str) -> golden.GoldenCase:
    return next(c for c in CASES.values() if c.type.value == type_)


def record(case_, *, given=True, declined=False, filter_=None, facets=None):
    spans = [{"accession": s.accession, "start_char": s.start_char, "end_char": s.end_char} for s in case_.spans]
    return {"contexts": spans if given else [{"accession": "0000000000-00-000000", "start_char": 0, "end_char": 5}],
            "declined": declined, "filter": filter_, "facets": facets, "response": ""}


def everything_indexed(case_):
    return {s.accession: [metrics.Range(s.accession, s.start_char, s.end_char)] for s in case_.spans}


def test_the_first_cause_that_holds_is_the_tag():
    c = case("text_lookup")
    indexed = everything_indexed(c)
    assert failures.cause(c, record(c), failures.unparsed(c, {}), 1.0) == "parsing"
    assert failures.cause(c, record(c, filter_=["0000000000-00-000000"]), [], 1.0) == "retrieval:filter"
    assert failures.cause(c, record(c, given=False), failures.unparsed(c, indexed), 0.0) == "retrieval:ranking"
    assert failures.cause(c, record(c, declined=True), [], 1.0) == "wrong_refusal"
    assert failures.cause(c, record(c), [], 1.0) == "generation"


def test_a_follow_up_resolved_to_another_period_is_the_rewrites():
    c = case("follow_up")
    gold = next(iter(failures.gold_periods(c)))
    wrong = {"periods": [{"ticker": gold[0], "fiscal_year": (gold[1] or 2000) - 3, "fiscal_period": gold[2]}],
             "metric": None}
    assert failures.facets_consistent(c, record(c, facets=wrong)) is False
    assert failures.cause(c, record(c, facets=wrong), [], 0.0) == "retrieval:rewrite"


def test_what_counts_as_a_failure():
    c = case("text_lookup")
    assert failures.failed(c, record(c, declined=True), {}) == ["declined"]
    assert failures.failed(c, record(c), {"answer_correctness": 0.3})[0] == "correctness 0.30"
    unanswerable = case("unanswerable")
    assert failures.failed(unanswerable, record(unanswerable, declined=True), {}) == []
    assert failures.failed(unanswerable, record(unanswerable), {}) == ["answered an unanswerable question"]


def test_flags_name_the_phase_that_owns_the_fix():
    q4 = next(c for c in CASES.values() if any(p.fiscal_period == "Q4" for p in c.about))
    assert "q4" in failures.flags(q4)
    assert "summary" in failures.flags(case("summary"))

