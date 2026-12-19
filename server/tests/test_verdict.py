"""The verdict (ROADMAP 7.4): the verifier and the checker read the answer once it is sent, and the answer is
called supported, partly unsupported, declined or unchecked, with a mark on each claim."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from backend import claim_check, numeric_check as nc, verdict
from backend.verdict import CHECK, SUPPORTED, UNCHECKED, UNSUPPORTED
from evaluation.evaluate import RESULTS_DIR
from schemas import Answer, ClaimCheck, ClaimChecks
from utils import config

pytestmark = pytest.mark.roadmap("7.4")

PRINTED = "Total net sales were $478,834 million in fiscal 2026. Services grew."


def answer(*claims: str) -> Answer:
    return Answer.model_validate({"claims": [{"text": t, "citations": [1]} for t in claims], "declined": False,
                                  "decline_reason": None})


def checked(*verdicts: str) -> claim_check.Checked:
    return claim_check.Checked([ClaimCheck(claim=i, verdict=v, reason="" if v == "supported" else "the model's reason")
                                for i, v in enumerate(verdicts, start=1)], "checked")


def numbers(a: Answer, text: str = PRINTED) -> list[nc.ClaimNumbers]:
    return nc.check_answer(a, [nc.Excerpt(1, text)])


# --- Claim by claim --------------------------------------------------------------------------------------------

def test_a_figure_the_verifier_cannot_find_is_unsupported_whatever_the_checker_says():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.")
    v = verdict.decide(a, numbers(a), checked("supported"))
    assert (v.verdict, v.claims[0].status, v.claims[0].by) == ("partly unsupported", UNSUPPORTED, "verifier")
    assert v.claims[0].reasons == ["$999,999 million is not in the passages this claim cites"]


def test_the_checkers_reason_goes_to_the_trace_not_the_reader():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.")
    c = verdict.decide(a, numbers(a), checked("unsupported")).claims[0]
    assert c.by == "both" and c.detail == "the model's reason" and "the model's reason" not in c.reasons


def test_a_checker_objection_to_a_claim_whose_figures_are_found_is_only_a_check():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    v = verdict.decide(a, numbers(a), checked("unsupported"))
    assert (v.claims[0].status, v.claims[0].reasons, v.verdict) == (CHECK, [verdict.CHECKER_ONLY], "supported")


def test_a_claim_with_no_figure_is_the_checkers():
    a = answer("Services grew.", "Services grew a lot.", "Apple makes phones.")
    v = verdict.decide(a, numbers(a), checked("supported", "partly", "unsupported"))
    assert [c.status for c in v.claims] == [SUPPORTED, CHECK, UNSUPPORTED] and v.verdict == "partly unsupported"


def test_a_check_that_did_not_run_never_makes_an_answer_supported():
    assert verdict.decide(answer("Services grew."), None, None).verdict == "unchecked"
    failed = claim_check.Checked(None, "the claim check call failed")
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.", "Services grew.")
    v = verdict.decide(a, numbers(a), failed)
    assert [c.status for c in v.claims] == [SUPPORTED, UNCHECKED] and v.verdict == "unchecked"
    without_verifier = verdict.decide(answer("Apple's total net sales were $478,834 million."), None, checked("unsupported"))
    assert without_verifier.claims[0].status == CHECK


def test_a_reading_that_does_not_match_the_claims_counts_as_not_run():
    a = answer("Services grew.", "Apple makes phones.")
    v = verdict.decide(a, numbers(a), checked("unsupported"))           # one check for two claims
    assert v.verdict == "unchecked" and all(c.status == UNCHECKED for c in v.claims)


def test_a_declined_answer_is_declined_with_no_check():
    declined = Answer(claims=[], declined=True, decline_reason="The filing does not say.")
    assert verdict.decide(declined, None, None).verdict == "declined"
    assert verdict.run(declined, [], [], None, None) == (verdict.Verdict("declined"), None)


def test_the_event_names_the_verdict_the_counts_and_each_mark():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.", "Services grew.")
    event = verdict.decide(a, numbers(a), checked("supported", "supported")).as_event()
    assert event == {"type": "verdict", "verdict": "partly unsupported", "reason": "",
                     "counts": {"supported": 1, "check": 0, "unsupported": 1, "unchecked": 0},
                     "claims": [{"n": 1, "status": "unsupported", "by": "verifier",
                                 "reasons": ["$999,999 million is not in the passages this claim cites"]},
                                {"n": 2, "status": "supported", "reasons": [], "by": "checker"}]}


# --- Running it, as the app does ---------------------------------------------------------------------------------

class Chunk(SimpleNamespace):
    def __init__(self, text, start=0, end=1000, kind="text"):
        super().__init__(text=text, start_char=start, end_char=end, accession="0000320193-26-000026", kind=kind,
                         ticker="AAPL", form="10-K", fiscal_year=2026, fiscal_period="FY", section="")


class Provider:
    def __init__(self, checks):
        self.checks, self.calls = checks, 0

    def for_stage(self, stage):
        assert stage == "check"
        return self

    def complete_validated(self, system, prompt, schema, sources=None, retries=None):
        self.calls += 1
        if isinstance(self.checks, Exception):
            raise self.checks
        return ClaimChecks.model_validate({"checks": self.checks}, context={"sources": sources})


class Lender:
    """Lends a connection whose tables query returns `rows` (as `db.tables.overlapping_many` reads them)."""

    def __init__(self, rows=(), fail=False):
        self.rows, self.fail, self.lent = list(rows), fail, 0

    def __call__(self):
        self.lent += 1
        if self.fail:
            raise RuntimeError("connection lost")
        rows = self.rows

        class Lent:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params=()):
                return SimpleNamespace(fetchall=lambda: rows)
        return Lent()


SUPPORTED_REPLY = [{"claim": 1, "verdict": "supported", "reason": ""}]
TABLE = {"caption": "(In millions)", "header": [["(In millions)", "2026"]],
         "rows": [{"label": "Total net sales", "cells": ["$478,834"], "values": [478834.0], "start_char": 10, "end_char": 90}]}


def test_both_checks_run_and_the_stored_table_is_read_in_one_query():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    provider, lender = Provider(SUPPORTED_REPLY), Lender([(0, 0, "", "", TABLE)])
    v, checks = verdict.run(a, [(Chunk("Total net sales | $ | 478,834"), 0.9)], [], provider, lender)
    assert (v.verdict, v.claims[0].by, provider.calls, lender.lent) == ("supported", "both", 1, 1)
    excerpt = verdict.excerpts_for(lender, a, [(Chunk("Total net sales | $ | 478,834"), 0.9)])[0]
    assert excerpt.rows and excerpt.printed[0].label == "Total net sales" and excerpt.ticker == "AAPL"


def test_a_failed_table_read_or_checker_leaves_the_other():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    retrieved = [(Chunk("Total net sales | $ | 478,834"), 0.9)]
    v, _ = verdict.run(a, retrieved, [], Provider(SUPPORTED_REPLY), Lender(fail=True))
    assert v.verdict == "supported" and v.claims[0].by == "checker"
    from backend.llm import ProviderError
    wrong = answer("Apple's total net sales were $1 million in fiscal 2026.")
    v, checks = verdict.run(wrong, retrieved, [], Provider(ProviderError("down")), Lender())
    assert v.verdict == "partly unsupported" and not checks.checked


def test_a_fact_is_never_looked_for_in_the_stored_tables():
    fact = Chunk("XBRL fact from the AAPL 10-K for fiscal 2026 full year: Total net sales. Period: the fiscal year "
                 "ended September 26, 2026. Concept: Revenues. Value: $478,834 million.", start=-1, end=-1, kind="fact")
    lender = Lender()
    v, _ = verdict.run(answer("Apple's total net sales were $478,834 million in fiscal 2026."), [(fact, 1.0)], [],
                       Provider(SUPPORTED_REPLY), lender)
    assert v.verdict == "supported" and lender.lent == 0


@pytest.mark.verdict_on
def test_the_verdict_runs_after_the_answer_and_is_not_the_readers_wait():
    from backend import query_processor
    from backend.query_processor import QueryTrace
    from utils.preprocessing import preprocess

    trace = QueryTrace(query=preprocess("What were Apple's total net sales?"))
    trace.retrieved = [(Chunk("Total net sales | $ | 478,834"), 0.9)]
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    pieces = list(query_processor._answering(trace, lambda: a, Provider(SUPPORTED_REPLY), Lender())())
    assert "".join(pieces).startswith("Apple's total net sales") and trace.verdict.verdict == "supported"
    assert "verdict" in trace.timings and trace.api_calls == 1
    assert trace.total_seconds == pytest.approx(trace.timings["answer"])
    assert trace.after_seconds == pytest.approx(trace.timings["verdict"])


@pytest.mark.verdict_on
def test_the_build_runs_the_verdict():
    assert config.VERDICT is True


def test_the_evaluation_reports_the_verdicts_unsupported_claims():
    from evaluation import evaluate, golden

    cases = [c for c in golden.load(golden.GOLDEN) if c.spans][:2]
    event = {"verdict": "partly unsupported", "claims": [{"n": 1, "status": "unsupported"}, {"n": 2, "status": "supported"}]}
    records = {c.id: {"case_id": c.id, "declined": False, "verdict": event, "contexts": [], "response": "",
                      "answer": {"claims": [{"text": "x", "citations": [1]}], "declined": False, "decline_reason": None},
                      "usage": [], "route": "retrieval", "seconds": 1.0, "after_seconds": 2.0, "cost": 0.0,
                      "tokens": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
                      "api_calls": 1, "invalid": [], "facets": None} for c in cases}
    result = evaluate.build_result("t", 0, cases, records, {c.id: {} for c in cases}, {}, None, {"version": 1}, "x")
    assert result["metrics"]["unsupported_claim_rate"]["value"] == 0.5
    assert result["verdicts"] == {"partly unsupported": 2} and result["after_seconds"]["p50"] == 2.0


# --- The record (7.4's "done when") -------------------------------------------------------------------------------

def test_the_unsupported_claim_rate_is_on_record_before_and_after():
    """Before the verdict every planted error reaches the reader unmarked; after it, almost none does."""
    path = RESULTS_DIR / "verdict_check.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.verification verdict --run phase7_rewrite")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert sum(result["answer_verdicts"].values()) == result["answers_checked"] >= 80
    total = result["planted"]["total"]
    assert total["unmarked_before"] == total["planted"] > 200
    assert total["unmarked_after"] < 0.02 * total["planted"]
    assert total["not_marked_unsupported_after"] < 0.2 * total["planted"]
    by_kind = result["planted"]["by_kind"]
    for kind in ("figure", "citation", "company", "direction"):
        assert by_kind[kind]["detection"]["value"] > 0.8, kind


def test_the_checker_decides_where_nothing_printed_says_which_way_a_figure_moved():
    a = answer("Apple's total net sales fell by $478,834 million in fiscal 2026.")
    v = verdict.decide(a, numbers(a), checked("unsupported"))
    assert (v.claims[0].status, v.claims[0].by) == (UNSUPPORTED, "checker")
    partly = verdict.decide(a, numbers(a), checked("partly"))
    assert partly.claims[0].status == CHECK, "only an outright objection"
    level = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    assert verdict.decide(level, numbers(level), checked("unsupported")).claims[0].status == CHECK
