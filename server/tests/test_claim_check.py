"""Claim checking (ROADMAP 7.2): one gpt-oss-20b call checks every claim against its citations.

The offline evaluation is `python -m evaluation.claim_check`; its result is
`evaluation/results/claim_check.json`.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from backend import claim_check
from backend.llm import ProviderError
from backend.providers.base import Provider
from evaluation import claim_check as offline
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


def reply(*verdicts: tuple[str, str]) -> str:
    return json.dumps({"checks": [{"claim": i, "verdict": v, "reason": why}
                                  for i, (v, why) in enumerate(verdicts, start=1)]})


class Queue(Provider):
    """Replies in turn, and keeps (system, prompt) for each call."""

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


# --- The reply ---------------------------------------------------------------------------------

def test_a_check_is_numbered_and_says_why_unless_supported():
    ClaimChecks.parse(reply(("supported", ""), ("unsupported", "the figure is 124,000")), sources=2)
    with pytest.raises(ValidationError, match="say what is missing"):
        ClaimChecks.parse(reply(("supported", ""), ("partly", "")), sources=2)


@pytest.mark.parametrize("raw, why", [
    (reply(("supported", "")), "one check for each"),                                # one claim short
    (reply(("supported", ""), ("supported", ""), ("supported", "")), "one check for each"),   # one too many
    (json.dumps({"checks": [{"claim": 2, "verdict": "supported", "reason": ""},
                            {"claim": 1, "verdict": "supported", "reason": ""}]}), "in order"),
])
def test_the_checks_must_be_the_claims_in_order(raw, why):
    with pytest.raises(ValidationError, match=why):
        ClaimChecks.parse(raw, sources=2)


def test_a_verdict_is_one_of_three():
    with pytest.raises(ValidationError):
        ClaimChecks.parse(reply(("probably", "x"), ("supported", "")), sources=2)


def test_the_schema_stays_in_strict_mode():
    schema = ClaimChecks.response_schema()
    assert schema["required"] == ["checks"]
    assert schema["$defs"]["ClaimCheck"]["additionalProperties"] is False
    assert schema["$defs"]["ClaimCheck"]["properties"]["verdict"]["enum"] == ["supported", "partly", "unsupported"]


# --- The check ---------------------------------------------------------------------------------

def test_one_call_checks_every_claim():
    provider = Queue(reply(("supported", ""), ("unsupported", "net income is 124,000")))
    checked = claim_check.check(ANSWER, EXCERPTS, provider)
    assert checked.verdicts == ["supported", "unsupported"]
    assert checked.flagged == [2] and checked.counts == {"supported": 1, "partly": 0, "unsupported": 1}
    assert len(provider.prompts) == 1 and provider.stages == ["check"]
    assert checked.model_calls == 1                # the one call the trace has not counted


def test_each_claim_is_shown_beside_the_excerpts_it_cites_and_no_others():
    provider = Queue(reply(("supported", ""), ("supported", "")))
    claim_check.check(ANSWER, EXCERPTS, provider)
    system, user = provider.prompts[0]
    assert "[1] Source: AAPL 10-K, fiscal 2026 full year\nTotal net sales" in user
    assert "[2] Source:" in user and "Nine months ended" not in user          # [3] is cited by nothing
    assert "1. Apple's total net sales were $478,834 million in fiscal 2026. (cites 1)" in user
    assert "2. Apple's net income was $130,000 million in fiscal 2026. (cites 2)" in user
    assert system.startswith("You check the claims of an answer")


def test_the_calculators_lines_go_with_the_claims():
    provider = Queue(reply(("supported", ""), ("supported", "")))
    claim_check.check(ANSWER, EXCERPTS, provider, worked=["Q4 = 478,834 - 364,357 = 114,477 million USD"])
    user = provider.prompts[0][1]
    assert "What the calculator worked out:\n- Q4 = 478,834 - 364,357 = 114,477 million USD" in user
    assert "What the calculator worked out" not in claim_check.request(ANSWER, EXCERPTS)[1]


def test_a_declined_answer_has_nothing_to_check():
    declined = Answer(claims=[], declined=True, decline_reason="The filing does not say.")
    provider = Queue()
    checked = claim_check.check(declined, EXCERPTS, provider)
    assert checked.checks == [] and checked.reason == "nothing to check" and provider.prompts == []
    assert checked.model_calls == 0


def test_a_reply_that_does_not_validate_leaves_the_answer_unchecked():
    provider = Queue(reply(("supported", "")), reply(("supported", "")), reply(("supported", "")))   # one check, two claims
    checked = claim_check.check(ANSWER, EXCERPTS, provider)
    assert checked.checks is None and not checked.checked
    assert checked.reason == "the claim check did not validate" and checked.flagged == []


def test_a_failed_call_never_takes_the_question_down():
    checked = claim_check.check(ANSWER, EXCERPTS, Queue(raises=ProviderError("rate limited")))
    assert checked.checks is None and checked.reason == "the claim check call failed"
    assert claim_check.check(ANSWER, EXCERPTS, None).reason == "no provider to check with"


def test_a_reply_that_fails_validation_is_asked_again():
    provider = Queue(reply(("supported", "")), reply(("supported", ""), ("supported", "")))
    assert claim_check.check(ANSWER, EXCERPTS, provider).verdicts == ["supported", "supported"]
    assert "one check for each" in provider.prompts[1][1]           # the retry shows what was wrong


def test_the_excerpt_label_is_the_rerankers_header_line():
    from vectorstore.reranker import header

    assert header("AAPL", "10-K", 2026, "FY", "MD&A", "x").split("\n")[0] == claim_check.label(
        "AAPL", "10-K", 2026, "FY", "MD&A")


def test_the_check_has_its_own_stage_at_temperature_zero_on_the_cheap_model():
    assert config.GROQ_STAGES["check"] == (config.GROQ_CHEAP_MODEL, "low")
    assert config.GROQ_STAGE_TEMPERATURES["check"] == 0.0


def test_the_pipeline_does_not_check_until_asked():
    assert config.CLAIM_CHECK is False


def test_the_prompt_names_what_claims_go_wrong_on():
    for word in ("column", "unit", "shares", "nine months", "calculator", "worldwide"):
        assert word in prompts.CLAIM_CHECK_SYSTEM


# --- Planted errors (the offline measure) -------------------------------------------------------

def test_a_planted_figure_is_one_other_figure():
    twin = offline.change_figure("Apple's total net sales were $478,834 million in fiscal 2026.")
    assert twin == "Apple's total net sales were $550,659 million in fiscal 2026."
    assert offline.change_figure("Growth was 4% on $10 million.") is None           # two figures
    assert offline.change_figure("Sales rose in fiscal 2026.") is None              # none (a year is not a figure)
    assert offline.change_figure("Margin was 4.0%.") == "Margin was 4.6%."
    assert offline.change_figure("There were 3 segments.") != "There were 3 segments."


def test_a_planted_period_is_the_year_before():
    assert offline.move_year("Net sales were $5 million in fiscal 2026.") == "Net sales were $5 million in fiscal 2025."
    assert offline.move_year("Net sales were $5 million.") is None


def test_the_planted_claim_is_the_first_supported_one_that_can_change():
    twin, n = offline.planted(ANSWER, ["supported", "supported"], "figure")
    assert n == 1 and twin.claims[0].text != ANSWER.claims[0].text and twin.claims[1] == ANSWER.claims[1]
    twin, n = offline.planted(ANSWER, ["unsupported", "supported"], "figure")
    assert n == 2
    assert offline.planted(ANSWER, ["unsupported", "unsupported"], "figure") is None


def test_the_checker_is_keyed_by_what_decides_it():
    first = offline.settings_key()
    assert first == offline.settings_key()
    old = prompts.CLAIM_CHECK_SYSTEM
    try:
        prompts.CLAIM_CHECK_SYSTEM = old + " Be strict."
        assert offline.settings_key() != first
    finally:
        prompts.CLAIM_CHECK_SYSTEM = old


# --- The pipeline, when on ------------------------------------------------------------------------

def test_the_pipeline_checks_after_the_answer_when_asked(monkeypatch):
    from backend import query_processor
    from backend.query_processor import QueryTrace
    from utils.preprocessing import preprocess

    class Chunk:
        ticker, form, fiscal_year, fiscal_period, section, text = "AAPL", "10-K", 2026, "FY", "MD&A", "Net sales | 478,834"

    monkeypatch.setattr(config, "CLAIM_CHECK", True)
    trace = QueryTrace(query=preprocess("What were Apple's net sales?"))
    trace.retrieved = [(Chunk(), 0.9)]
    answer = Answer.model_validate({"claims": [{"text": "Net sales were $478,834 million.", "citations": [1]}],
                                    "declined": False, "decline_reason": None})
    provider = Queue(reply(("supported", "")))
    pieces = list(query_processor._answering(trace, lambda: answer, provider)())
    assert "".join(pieces) == "Net sales were $478,834 million. [1]"
    assert trace.checked.verdicts == ["supported"] and "check" in trace.timings and trace.api_calls == 1
    assert "[1] Source: AAPL 10-K, fiscal 2026 full year | MD&A" in provider.prompts[0][1]


def test_the_pipeline_does_not_check_when_off(monkeypatch):
    from backend import query_processor
    from backend.query_processor import QueryTrace
    from utils.preprocessing import preprocess

    trace = QueryTrace(query=preprocess("q"))
    provider = Queue()
    list(query_processor._answering(trace, lambda: ANSWER, provider)())
    assert trace.checked is None and provider.prompts == []


# --- The record (7.2's "done when") -------------------------------------------------------------------

def test_the_check_is_on_record_with_planted_errors_and_nli():
    """The offline check ran on the 7.1 build's answers: every answer checked, the planted errors measured,
    and the NLI second opinion compared."""
    path = offline.RESULTS_DIR / "claim_check.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.claim_check")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["unchecked"] == [], "an answer was not checked"
    assert result["claims"] == sum(result["verdicts"].values())
    assert result["metrics"]["unsupported_claim_rate"]["n"] == result["answers_checked"]
    assert set(result["planted"]) == {"figure", "period"}
    assert result["planted"]["figure"]["detection"]["value"] > 0.9
    assert "kappa" in result["nli"]
