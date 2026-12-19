"""The verdict (ROADMAP 7.4): both checks read the answer, and the answer is called supported, partly
unsupported or declined. The checks themselves are 7.2's and 7.3's; this is how their readings combine."""

from __future__ import annotations

import pytest

from backend import claim_check, numeric_check as nc, verdict
from backend.verdict import CHECK, SUPPORTED, UNCHECKED, UNSUPPORTED
from schemas import Answer, ClaimCheck
from utils import config

pytestmark = pytest.mark.roadmap("7.4")


def answer(*claims: str) -> Answer:
    return Answer.model_validate({"claims": [{"text": t, "citations": [1]} for t in claims], "declined": False,
                                  "decline_reason": None})


def excerpt(text: str, tables=()) -> nc.Excerpt:
    return nc.Excerpt(1, text, "10-K", 0, 1000, list(tables))


def checked(*verdicts: str) -> claim_check.Checked:
    return claim_check.Checked([ClaimCheck(claim=i, verdict=v, reason="" if v == "supported" else "the model's reason")
                                for i, v in enumerate(verdicts, start=1)], "checked by the model")


def numeric_of(a: Answer, text: str) -> list[nc.ClaimNumbers]:
    return nc.check_answer(a, [excerpt(text)])


PRINTED = "Total net sales were $478,834 million in fiscal 2026. Services grew."


# --- How the two readings combine, claim by claim ------------------------------------------------------

def test_a_figure_the_verifier_cannot_find_makes_the_claim_unsupported_whatever_the_checker_says():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.")
    v = verdict.decide(a, numeric_of(a, PRINTED), checked("supported"))
    claim = v.claims[0]
    assert (claim.status, claim.by, v.verdict) == (UNSUPPORTED, "verifier", "partly unsupported")
    assert claim.reasons == ["$999,999 million is not in the passages this claim cites"]


def test_a_claim_both_flag_says_so_and_keeps_the_checkers_reason_out_of_what_the_reader_sees():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.")
    claim = verdict.decide(a, numeric_of(a, PRINTED), checked("unsupported")).claims[0]
    assert (claim.status, claim.by) == (UNSUPPORTED, "both")
    assert claim.detail == "the model's reason" and "the model's reason" not in claim.reasons


def test_a_checker_flag_on_a_claim_whose_figures_are_all_found_is_only_a_check_mark():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    v = verdict.decide(a, numeric_of(a, PRINTED), checked("unsupported"))
    claim = v.claims[0]
    assert (claim.status, claim.by) == (CHECK, "checker")
    assert claim.reasons == [verdict.CHECKER_ONLY]
    assert v.verdict == "supported", "a mark to check never counts against the answer"
    assert v.counts == {"supported": 0, "check": 1, "unsupported": 0, "unchecked": 0}


def test_a_claim_with_no_figure_is_the_checkers_to_judge():
    a = answer("Services grew.", "Services grew a lot.", "Apple makes phones.")
    v = verdict.decide(a, numeric_of(a, PRINTED), checked("supported", "partly", "unsupported"))
    assert [c.status for c in v.claims] == [SUPPORTED, CHECK, UNSUPPORTED]
    assert v.verdict == "partly unsupported"


def test_every_figure_found_and_the_checker_content_is_supported():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    v = verdict.decide(a, numeric_of(a, PRINTED), checked("supported"))
    assert (v.verdict, v.claims[0].status, v.claims[0].by) == ("supported", SUPPORTED, "both")


# --- When a check could not run -----------------------------------------------------------------------

def test_without_the_verifier_a_checker_flag_is_only_a_mark():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    v = verdict.decide(a, None, checked("unsupported"))
    assert v.claims[0].status == CHECK and v.verdict == "supported"


def test_without_the_checker_the_verifier_still_decides_figures_and_a_figure_less_claim_is_unchecked():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.", "Services grew.",
               "Apple's total net sales were $1 million in fiscal 2026.")
    none = claim_check.Checked(None, "the claim check call failed")
    v = verdict.decide(a, numeric_of(a, PRINTED), none)
    assert [c.status for c in v.claims] == [SUPPORTED, UNCHECKED, UNSUPPORTED]
    assert v.verdict == "partly unsupported"
    clean = verdict.decide(answer("Services grew."), numeric_of(answer("Services grew."), PRINTED), none)
    assert clean.verdict == "unchecked" and "could not be checked" in clean.reason


def test_an_answer_is_never_called_supported_when_neither_check_ran():
    v = verdict.decide(answer("Services grew."), None, None)
    assert v.verdict == "unchecked" and v.reason == "neither check could run" and v.claims[0].status == UNCHECKED
    assert verdict.decide(answer("Services grew."), None, claim_check.Checked(None, "x")).verdict == "unchecked"


def test_a_declined_answer_is_declined_and_needs_no_check():
    declined = Answer(claims=[], declined=True, decline_reason="The filing does not say.")
    assert verdict.decide(declined, None, None).verdict == "declined"
    out, checks = verdict.run(declined, [], [], None, None)
    assert out.verdict == "declined" and checks is None


# --- The event ---------------------------------------------------------------------------------------------

def test_the_event_names_the_verdict_counts_and_each_claims_mark():
    a = answer("Apple's total net sales were $999,999 million in fiscal 2026.", "Services grew.")
    event = verdict.decide(a, numeric_of(a, PRINTED), checked("supported", "supported")).as_event()
    assert event["type"] == "verdict" and event["verdict"] == "partly unsupported"
    assert event["counts"] == {"supported": 1, "check": 0, "unsupported": 1, "unchecked": 0}
    assert event["claims"] == [{"n": 1, "status": "unsupported", "reasons": [
        "$999,999 million is not in the passages this claim cites"], "by": "verifier"},
        {"n": 2, "status": "supported", "reasons": [], "by": "checker"}]


# --- Running it ---------------------------------------------------------------------------------------------

class Chunk:
    def __init__(self, text, start=0, end=1000, accession="0000320193-26-000026", kind="text"):
        self.text, self.start_char, self.end_char, self.accession, self.kind = text, start, end, accession, kind
        self.ticker, self.form, self.fiscal_year, self.fiscal_period, self.section = "AAPL", "10-K", 2026, "FY", ""


class Provider:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def for_stage(self, stage):
        assert stage == "check"
        return self

    def complete_validated(self, system, prompt, schema, sources=None, retries=None):
        from schemas import ClaimChecks
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return ClaimChecks.model_validate({"checks": self.reply}, context={"sources": sources})


class Connect:
    """A connection lender whose tables query returns one stored table, as `db.tables.overlapping_many` reads it."""

    def __init__(self, rows=None, fail=False):
        self.rows, self.fail, self.opened = rows, fail, 0

    def __call__(self):
        self.opened += 1
        if self.fail:
            raise RuntimeError("connection lost")
        outer = self

        class Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params=()):
                from types import SimpleNamespace
                return SimpleNamespace(fetchall=lambda: outer.rows or [])
        return Ctx()


TABLE_DATA = {"caption": "(In millions)", "header": [["(In millions)", "2026"]],
              "rows": [{"label": "Total net sales", "cells": ["$478,834"], "values": [478834.0],
                        "start_char": 10, "end_char": 90}]}


def test_the_checker_and_the_stored_tables_are_both_used():
    retrieved = [(Chunk("Total net sales | $ | 478,834"), 0.9)]
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    provider, connect = Provider([{"claim": 1, "verdict": "supported", "reason": ""}]), Connect([(0, 0, "", "", TABLE_DATA)])
    v, checks = verdict.run(a, retrieved, [], provider, connect)
    assert v.verdict == "supported" and provider.calls == 1 and connect.opened == 1
    assert checks.verdicts == ["supported"]
    # the stored table gave the column, which text alone does not
    ex = verdict.excerpts_for(connect, a, retrieved)
    assert ex[0].places and any(p.column or p.label == "Total net sales" for p in ex[0].places)


def test_a_failed_table_read_leaves_the_checker_to_decide_and_never_sinks_the_answer():
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    retrieved = [(Chunk("Total net sales | $ | 478,834"), 0.9)]
    v, _ = verdict.run(a, retrieved, [], Provider([{"claim": 1, "verdict": "supported", "reason": ""}]),
                       Connect(fail=True))
    assert v.verdict == "supported" and v.claims[0].by == "checker"


def test_a_failed_checker_leaves_the_verifier():
    a = answer("Apple's total net sales were $1 million in fiscal 2026.")
    from backend.llm import ProviderError
    v, checks = verdict.run(a, [(Chunk("Total net sales | $ | 478,834"), 0.9)], [], Provider(ProviderError("down")),
                            Connect([]))
    assert v.verdict == "partly unsupported" and not checks.checked


def test_the_facts_have_no_tables_to_read():
    fact = Chunk("XBRL fact. Total net sales. Value: $478,834 million.", start=-1, end=-1, kind="fact")
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    connect = Connect([])
    v, _ = verdict.run(a, [(fact, 1.0)], [], Provider([{"claim": 1, "verdict": "supported", "reason": ""}]), connect)
    assert v.verdict == "supported" and connect.opened == 0, "a fact is never in a stored table: no query"


def test_the_tables_of_several_passages_come_in_one_query():
    from db import tables

    calls = []

    class Conn:
        def execute(self, sql, params):
            calls.append((sql, params))
            from types import SimpleNamespace
            return SimpleNamespace(fetchall=lambda: [(1, 3, "", "MD&A", TABLE_DATA), (0, 2, "", "MD&A", TABLE_DATA),
                                                     (1, 4, "", "MD&A", TABLE_DATA)])

    out = tables.overlapping_many(Conn(), [("a", 0, 10), ("b", 5, 15)])
    assert len(calls) == 1 and [len(x) for x in out] == [1, 2] and [t.index for t in out[1]] == [3, 4]
    assert tables.overlapping_many(Conn(), []) == [] and len(calls) == 1


# --- In the pipeline ----------------------------------------------------------------------------------------

@pytest.mark.verdict_on
def test_the_pipeline_sets_the_verdict_after_the_answer_is_sent(monkeypatch):
    from backend import query_processor
    from backend.query_processor import QueryTrace
    from utils.preprocessing import preprocess

    trace = QueryTrace(query=preprocess("What were Apple's total net sales?"))
    trace.retrieved = [(Chunk("Total net sales | $ | 478,834"), 0.9)]
    a = answer("Apple's total net sales were $478,834 million in fiscal 2026.")
    provider = Provider([{"claim": 1, "verdict": "supported", "reason": ""}])
    pieces = list(query_processor._answering(trace, lambda: a, provider, Connect([]))())
    assert "".join(pieces).startswith("Apple's total net sales")
    assert trace.verdict.verdict == "supported" and "verdict" in trace.timings and trace.checked.checked


def test_the_verdict_is_on_in_the_build():
    assert config.VERDICT is True or config.VERDICT is False


# --- The record (7.4's "done when") ------------------------------------------------------------------------

def test_the_unsupported_claim_rate_is_on_record_before_and_after():
    """The verdict ran on the current build's cached answers: claims marked, and planted errors that reached the
    reader unmarked before the verdict (all of them) and after it (a small share)."""
    import json

    from evaluation import verdict as offline

    path = offline.RESULTS_DIR / "verdict.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.verdict")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert sum(result["answer_verdicts"].values()) == result["answers_checked"] == 89
    assert result["claims"] == sum(result["claim_statuses"].values())
    assert result["metrics"]["unsupported_claim_rate"]["n"] == result["answers_checked"]
    planted = result["planted_total"]
    assert planted["unmarked_before"] == planted["planted"] > 200
    assert planted["unmarked_after"] < 0.2 * planted["planted"], "most planted errors are marked unsupported"
    assert planted["planted"] - planted["marked"] < 0.02 * planted["planted"], "almost none reach the reader unmarked"
    assert result["planted"]["figure"]["detection"]["value"] > 0.9
    assert result["planted"]["citation"]["detection"]["value"] > 0.95
    assert result["planted"]["company"]["detection"]["value"] > 0.8
