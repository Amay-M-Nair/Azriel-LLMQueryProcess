"""The claim checker (ROADMAP 7.2): one gpt-oss-20b call reads every claim against the excerpts it cites."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from backend import claim_check
from backend.llm import ProviderError
from backend.providers.base import Provider
from evaluation import verification
from evaluation.evaluate import RESULTS_DIR
from schemas import Answer, ClaimChecks
from utils import config, prompts

pytestmark = pytest.mark.roadmap("7.2")

EXCERPTS = [("AAPL 10-K, fiscal 2026 full year", "Total net sales | 478,834 | 416,161"),
            ("AAPL 10-K, fiscal 2026 full year", "Net income | 124,000 | 112,010"),
            ("AAPL 10-Q, fiscal 2026 Q3", "Nine months ended | 364,357")]
ANSWER = Answer.model_validate({"claims": [
    {"text": "Apple's total net sales were $478,834 million in fiscal 2026.", "citations": [1]},
    {"text": "Apple's net income was $130,000 million in fiscal 2026.", "citations": [2]}],
    "declined": False, "decline_reason": None})


def reply(*verdicts: str) -> str:
    return json.dumps({"checks": [{"claim": i, "verdict": v, "reason": "" if v == "supported" else "the reason"}
                                  for i, v in enumerate(verdicts, start=1)]})


class Queue(Provider):
    """Replies in turn; keeps every (system, prompt) and the stage asked for."""

    name = "fake"

    def __init__(self, *replies, raises=None):
        self.replies, self.raises, self.prompts, self.stages = list(replies), raises, [], []

    def for_stage(self, stage):
        self.stages.append(stage)
        return self

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        if self.raises:
            raise self.raises
        yield self.replies.pop(0)

    def check_ready(self):
        return None


def test_a_reply_has_one_check_per_claim_in_order_and_a_reason_unless_supported():
    ClaimChecks.parse(reply("supported", "unsupported"), sources=2)
    for bad in [reply("supported"), reply("supported", "supported", "supported"),
                json.dumps({"checks": [{"claim": 2, "verdict": "supported", "reason": ""},
                                       {"claim": 1, "verdict": "supported", "reason": ""}]}),
                json.dumps({"checks": [{"claim": 1, "verdict": "partly", "reason": ""},
                                       {"claim": 2, "verdict": "supported", "reason": ""}]}),
                json.dumps({"checks": [{"claim": 1, "verdict": "probably", "reason": "x"},
                                       {"claim": 2, "verdict": "supported", "reason": ""}]})]:
        with pytest.raises(ValidationError):
            ClaimChecks.parse(bad, sources=2)


def test_the_schema_stays_in_strict_mode():
    schema = ClaimChecks.response_schema()
    assert schema["$defs"]["ClaimCheck"]["additionalProperties"] is False
    assert schema["$defs"]["ClaimCheck"]["properties"]["verdict"]["enum"] == ["supported", "partly", "unsupported"]


def test_one_call_on_the_check_stage_reads_every_claim():
    provider = Queue(reply("supported", "unsupported"))
    checked = claim_check.check(ANSWER, EXCERPTS, provider)
    assert checked.verdicts == ["supported", "unsupported"] and checked.flagged == [2] and checked.model_calls == 1
    assert len(provider.prompts) == 1 and provider.stages == ["check"]


def test_a_claim_is_shown_with_only_the_excerpts_it_cites_under_their_own_numbers():
    provider = Queue(reply("supported", "supported"))
    claim_check.check(ANSWER, EXCERPTS, provider, worked=["Q4 = 478,834 - 364,357 = 114,477 million USD"])
    system, user = provider.prompts[0]
    assert "[1] Source: AAPL 10-K, fiscal 2026 full year\n" in user and "Total net sales" in user
    assert "Nine months ended" not in user
    assert "1. Apple's total net sales were $478,834 million in fiscal 2026. (cites 1)" in user
    assert "What the calculator worked out:\n- Q4 = 478,834 - 364,357 = 114,477 million USD" in user
    assert system.startswith(prompts.CLAIM_CHECK_SYSTEM)


def test_a_reply_that_does_not_validate_is_asked_again_then_left_unchecked():
    provider = Queue(reply("supported"), reply("supported", "supported"))
    assert claim_check.check(ANSWER, EXCERPTS, provider).verdicts == ["supported", "supported"]
    assert "one check for each" in provider.prompts[1][1]
    never = claim_check.check(ANSWER, EXCERPTS, Queue(reply("supported"), reply("supported"), reply("supported")))
    assert never.checks is None and not never.checked and never.flagged == []


def test_a_failed_call_never_takes_the_question_down():
    assert claim_check.check(ANSWER, EXCERPTS, Queue(raises=ProviderError("down"))).reason == "the claim check call failed"
    assert claim_check.check(ANSWER, EXCERPTS, None).reason == "no provider to check with"
    declined = Answer(claims=[], declined=True, decline_reason="The filing does not say.")
    assert claim_check.check(declined, EXCERPTS, Queue()).checks == []


def test_the_label_is_the_rerankers_header_line():
    from vectorstore.reranker import header

    assert header("AAPL", "10-K", 2026, "FY", "MD&A", "x").split("\n")[0] == claim_check.label("AAPL", "10-K", 2026, "FY", "MD&A")


def test_the_check_runs_on_the_cheap_model_at_temperature_zero():
    assert config.GROQ_STAGES["check"] == (config.GROQ_CHEAP_MODEL, "low")
    assert config.GROQ_STAGE_TEMPERATURES["check"] == 0.0


def test_the_checkers_replies_are_cached_by_the_exact_request(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "CHECK_CACHE", tmp_path)
    calls = []

    def original(answer, excerpts, provider, worked=()):
        calls.append(1)
        return claim_check.check(answer, excerpts, Queue(reply("supported", "partly")), worked)

    cached = verification.cached_checks(original)
    first = cached(ANSWER, EXCERPTS, None)
    second = cached(ANSWER, EXCERPTS, None)
    assert first.verdicts == second.verdicts == ["supported", "partly"] and len(calls) == 1
    cached(ANSWER, EXCERPTS, None, ["a calculator line"])
    assert len(calls) == 2, "another request is another entry"


def test_the_checker_is_on_record_with_planted_errors():
    path = RESULTS_DIR / "checker.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.verification checker --run phase7_rewrite")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["answers_checked"] >= 80 and not result["unchecked"]
    assert result["planted"]["by_kind"]["figure"]["detection"]["value"] > 0.9
