"""The model provider, on Groq and on Bedrock: what it sends, what it returns, and how it fails.

No network: each SDK's client is a fake that records the requests and plays back replies shaped like the real ones.
"""

import json
from types import SimpleNamespace

import groq
import httpx
import openai
import pytest

from backend.providers import groq_provider
from backend.providers.base import InvalidReply, OutOfTokens, ProviderError, ProviderNotReady, schema_instruction
from backend.providers.groq_provider import GroqProvider
from schemas import Answer, IntentResult
from utils import check, config

pytestmark = pytest.mark.roadmap("3.2")

STRONG, CHEAP = config.GROQ_MODEL, config.GROQ_CHEAP_MODEL
TWIN, CHEAP_TWIN = config.BEDROCK_TWINS[STRONG], config.BEDROCK_TWINS[CHEAP]
INTENT = '{"intent": "document_query", "requires_retrieval": true}'
ANSWER = json.dumps({"claims": [{"text": "Net sales were $478,834 million.", "citations": [1]}],
                     "declined": False, "decline_reason": None})
A_DAY = 3600      # a rate limit asking for this long is Groq's daily cap


def completion(content=INTENT, finish="stop"):
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=60,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
                            prompt_tokens_details=SimpleNamespace(cached_tokens=64))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                           usage=usage)


def refused(code, retry_after=None, sdk=groq):
    """The SDK's error for an HTTP status."""
    cls = {401: "AuthenticationError", 403: "PermissionDeniedError", 404: "NotFoundError", 413: "APIStatusError",
           429: "RateLimitError", 503: "InternalServerError"}[code]
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://host.example"))
    return getattr(sdk, cls)(f"error {code}", response=response, body=None)


class FakeClient:
    """Answers each request with its model's next outcome: a completion, or an error to raise."""

    def __init__(self, script):
        self.script, self.requests = script, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        outcome = self.script[request["model"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def hosts(monkeypatch):
    """A factory: scripted clients for Groq and, with a script of its own, Bedrock; and the waits, in seconds."""
    slept = []
    monkeypatch.setattr(groq_provider.time, "sleep", slept.append)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")

    def install(on_groq, on_bedrock=None):
        clients = FakeClient(on_groq), FakeClient(on_bedrock or {})
        if on_bedrock is None:                    # .env may hold a real key, never used by a test
            monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR, raising=False)
        else:
            monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "bedrock-test-key")
        monkeypatch.setattr(GroqProvider, "_client", lambda self: clients[0])
        monkeypatch.setattr(GroqProvider, "_bedrock_client", lambda self: clients[1])
        return *clients, slept
    return install


def ask(provider=None):
    return (provider or GroqProvider()).complete_structured("sys", "q", IntentResult)


# --- What is sent, and what comes back ---------------------------------------------------

def test_groq_is_sent_the_strict_schema_and_the_reply_is_validated(hosts):
    client, _, _ = hosts({CHEAP: [completion()]})
    assert ask(GroqProvider().for_stage("classify")) == IntentResult(intent="document_query", requires_retrieval=True)
    sent = client.requests[0]
    assert sent["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "intent_result", "schema": IntentResult.response_schema(), "strict": True}}
    assert sent["model"] == CHEAP and sent["reasoning_effort"] == "low" and sent["temperature"] == 0.0
    assert sent["include_reasoning"] is False
    assert sent["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]


def test_answers_are_held_to_the_questions_excerpts(hosts):
    hosts({STRONG: [completion(ANSWER), completion(ANSWER)]})
    answering = GroqProvider().for_stage("answer")
    assert answering.complete_structured("s", "q", Answer, sources=5).cited == [1]
    with pytest.raises(InvalidReply, match="no excerpts to cite"):
        answering.complete_structured("s", "q", Answer, sources=0)


def test_an_invalid_reply_keeps_what_a_retry_needs(hosts):
    bad = '{"claims": [], "declined": true, "decline_reason": null}'
    hosts({STRONG: [completion(bad)]})
    with pytest.raises(InvalidReply, match="must say what the excerpts do not cover") as caught:
        GroqProvider().complete_structured("s", "q", Answer, sources=5)
    assert caught.value.raw == bad and caught.value.schema is Answer
    assert isinstance(caught.value, ProviderError), "callers that fall back on ProviderError still do"


@pytest.mark.roadmap("1.7")
def test_usage_is_metered_with_its_stage(hosts):
    hosts({CHEAP: [completion()]})
    seen = []
    ask(GroqProvider().metered(seen.append).for_stage("classify"))
    assert seen == [{"model": CHEAP, "host": "groq", "prompt_tokens": 100, "cached_tokens": 64,
                     "completion_tokens": 60, "reasoning_tokens": 40, "stage": "classify"}]


@pytest.mark.roadmap("0.6")
def test_each_stage_gets_its_model_and_effort_on_a_copy():
    provider = GroqProvider(api_key="typed")
    for stage, (model, effort) in config.GROQ_STAGES.items():
        staged = provider.for_stage(stage)
        assert (staged.model, staged.reasoning_effort, staged.api_key) == (model, effort, "typed")
    assert provider.for_stage("not-a-stage").model == STRONG
    assert (provider.model, provider.reasoning_effort) == (STRONG, config.GROQ_REASONING_EFFORT)


# --- How it fails -------------------------------------------------------------------------

def test_a_rate_limited_model_falls_through_to_the_next(hosts):
    client, _, slept = hosts({STRONG: [refused(429, 7)], CHEAP: [completion()]})
    ask()
    assert [r["model"] for r in client.requests] == [STRONG, CHEAP]
    assert slept == [], "waited although another model was free"


@pytest.mark.parametrize("asked, waited", [(7, 7.0), (A_DAY, config.GROQ_MAX_WAIT)])
def test_it_waits_as_long_as_asked_up_to_a_cap_then_gives_up_with_a_reason(hosts, asked, waited):
    limited = [refused(429, asked) for _ in range(4)]
    _, _, slept = hosts({STRONG: limited[:2], CHEAP: limited[2:]})
    with pytest.raises(ProviderError, match="rate limit"):
        ask()
    assert slept == [waited]


@pytest.mark.parametrize("code, says", [(401, "rejected the API key"), (404, "GROQ_MODEL")])
def test_a_refusal_is_explained_and_not_retried(hosts, code, says):
    client, _, _ = hosts({STRONG: [refused(code)]})
    with pytest.raises(ProviderError, match=says):
        ask()
    assert len(client.requests) == 1


@pytest.mark.parametrize("reply, says", [(completion('{"intent": "gen', finish="length"), "ran out"),
                                         (completion(""), "empty reply"), (completion(None), "empty reply")])
def test_a_reply_lost_to_the_token_limit_is_explained(hosts, reply, says):
    hosts({STRONG: [reply]})
    with pytest.raises(OutOfTokens, match=says):
        ask()


def test_the_key(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")
    assert GroqProvider(api_key=" typed ").check_ready() == "typed", "a typed key wins over the environment's"
    assert check.main([]) == 0
    printed = capsys.readouterr().out
    assert "groq       READY" in printed and "gsk-from-env" not in printed
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ProviderNotReady, match="console.groq.com"):
        GroqProvider().check_ready()


# --- Bedrock (NEO D10) ----------------------------------------------------------------------

def test_a_rate_limited_120b_goes_to_bedrock_before_the_cheap_model(hosts):
    on_groq, on_bedrock, slept = hosts({STRONG: [refused(429, A_DAY)], CHEAP: []}, {TWIN: [completion()]})
    provider = GroqProvider(temperature=0.0)
    ask(provider)
    sent = on_bedrock.requests[0]
    assert [r["model"] for r in on_groq.requests] == [STRONG]
    assert sent["model"] == TWIN and sent["reasoning_effort"] == config.GROQ_REASONING_EFFORT
    assert "include_reasoning" not in sent and "response_format" not in sent, "Bedrock does not enforce a schema"
    assert sent["messages"][0]["content"] == "sys\n\n" + schema_instruction(IntentResult), "so the prompt holds it"
    assert provider.last_usage["host"] == "bedrock" and slept == [], "the app never waits while Bedrock is free"


def test_a_rate_limited_20b_stage_goes_to_its_twin(hosts):
    _, on_bedrock, _ = hosts({CHEAP: [refused(429, A_DAY)]}, {CHEAP_TWIN: [completion()]})
    ask(GroqProvider().for_stage("facets"))
    assert on_bedrock.requests[0]["model"] == CHEAP_TWIN and on_bedrock.requests[0]["reasoning_effort"] == "low"


def test_a_request_too_large_for_groq_goes_to_bedrock(hosts):
    _, _, slept = hosts({STRONG: [refused(413)]}, {TWIN: [completion()]})
    assert ask().intent == "document_query" and slept == []


def test_too_large_everywhere_says_so_and_is_not_asked_again(hosts):
    client, _, slept = hosts({STRONG: [refused(413)], CHEAP: [refused(413)]})
    with pytest.raises(ProviderError, match="too long for Groq"):
        ask()
    assert len(client.requests) == 2 and slept == []


def test_a_busy_bedrock_is_still_tried_again_when_groq_finds_it_too_large(hosts):
    hosts({STRONG: [refused(413), refused(413)], CHEAP: [refused(413)]},
          {TWIN: [refused(503, sdk=openai), completion()]})
    assert ask().intent == "document_query"


def test_both_models_have_a_twin_and_only_with_a_key(monkeypatch):
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "k")
    assert GroqProvider().candidates() == [("groq", STRONG), ("bedrock", TWIN), ("groq", CHEAP)]
    assert GroqProvider().for_stage("classify").candidates() == [("groq", CHEAP), ("bedrock", CHEAP_TWIN)]
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR)
    assert GroqProvider().candidates() == [("groq", STRONG), ("groq", CHEAP)]


def test_each_host_setting_forces_only_its_own_model(monkeypatch):
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "k")
    monkeypatch.setattr(config, "ANSWER_HOST", "bedrock")
    assert GroqProvider().candidates() == [("bedrock", TWIN)]
    assert GroqProvider().for_stage("facets").candidates()[0] == ("groq", CHEAP)
    monkeypatch.setattr(config, "ANSWER_HOST", None)
    monkeypatch.setattr(config, "CHEAP_HOST", "bedrock")
    assert GroqProvider().for_stage("facets").candidates() == [("bedrock", CHEAP_TWIN)]
    assert GroqProvider().candidates()[0] == ("groq", STRONG)
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR)
    with pytest.raises(ProviderError, match="CHEAP_HOST is Bedrock"):
        GroqProvider().for_stage("facets").candidates()


def test_the_evaluation_waits_out_a_short_limit_and_sends_the_daily_cap_to_bedrock(hosts, monkeypatch):
    monkeypatch.setattr(config, "BEDROCK_AFTER_WAIT", config.GROQ_MAX_WAIT)
    _, on_bedrock, slept = hosts({STRONG: [refused(429, 7), completion()]}, {TWIN: []})
    ask()
    assert slept == [7.0] and on_bedrock.requests == []
    slept.clear()
    _, on_bedrock, _ = hosts({STRONG: [refused(429, A_DAY)]}, {TWIN: [completion()]})
    ask()
    assert slept == [] and len(on_bedrock.requests) == 1
    _, on_bedrock, _ = hosts({STRONG: [refused(429, 7) for _ in range(config.GROQ_SHORT_WAITS + 1)]}, {TWIN: [completion()]})
    ask()
    assert slept == [7.0] * config.GROQ_SHORT_WAITS and len(on_bedrock.requests) == 1, "short waits are capped too"


@pytest.mark.parametrize("code, says", [(403, "Bedrock rejected AWS_BEARER_TOKEN_BEDROCK"),
                                        (429, f"Bedrock rate limit reached on: {STRONG}, {TWIN} on Bedrock")])
def test_what_bedrock_refused_is_named(hosts, monkeypatch, code, says):
    monkeypatch.setattr(config, "GROQ_FALLBACK_MODELS", [])
    hosts({STRONG: [refused(429, A_DAY) for _ in range(2)]}, {TWIN: [refused(code, sdk=openai) for _ in range(2)]})
    with pytest.raises(ProviderError, match=says):
        ask()
