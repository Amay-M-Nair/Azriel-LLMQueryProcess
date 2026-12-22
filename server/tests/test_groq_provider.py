"""The Groq provider: what it sends, what it streams, and how it fails.

No network: the SDK client is replaced by a fake that records each request
and plays back chunks shaped like Groq's streaming response.
"""

from types import SimpleNamespace

import groq
import httpx
import openai
import pytest

from backend import llm
from backend.providers import groq_provider
from backend.providers.base import ProviderError, ProviderNotReady
from backend.providers.groq_provider import GroqProvider
from utils import config

pytestmark = pytest.mark.roadmap("0.6")


def chunk(content=None, reasoning=None, usage=None):
    delta = SimpleNamespace(content=content, reasoning=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=usage, x_groq=None)


def usage(prompt=10, completion=30, reasoning=20):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )


def status_error(cls, code, retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))
    return cls(f"error {code}", response=response, body=None)


class FakeGroq:
    """Answers each create() with the next scripted outcome, per model."""

    def __init__(self, script):
        self.script = script          # model -> list of (chunks | exception)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.script[kwargs["model"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return iter(outcome)


@pytest.fixture
def fake(monkeypatch):
    slept = []
    monkeypatch.setattr(groq_provider.time, "sleep", slept.append)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")
    # Groq alone unless a test installs Bedrock: .env may hold a real Bedrock key.
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR, raising=False)
    monkeypatch.setattr(GroqProvider, "_bedrock_client", lambda self: pytest.fail("Bedrock was called"))

    def install(script):
        client = FakeGroq(script)
        client.slept = slept
        monkeypatch.setattr(GroqProvider, "_client", lambda self: client)
        return client
    return install


STRONG, CHEAP = config.GROQ_MODEL, config.GROQ_CHEAP_MODEL


def test_streams_answer_text_and_never_the_reasoning(fake):
    fake({STRONG: [[
        chunk(reasoning="Let me think about revenue..."),
        chunk(content="Revenue was "), chunk(content="$391bn [1]."),
        chunk(usage=usage(prompt=100, completion=60, reasoning=40)),
    ]]})
    provider = GroqProvider()
    assert "".join(provider.stream("sys", "q")) == "Revenue was $391bn [1]."
    assert provider.last_usage == {
        "model": STRONG, "host": "groq", "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 60,
        "reasoning_tokens": 40,
    }


def test_sends_effort_temperature_and_hides_reasoning(fake):
    client = fake({STRONG: [[chunk(content="ok")]]})
    list(GroqProvider(reasoning_effort="high", temperature=0.3).stream("sys", "q"))
    sent = client.requests[0]
    assert sent["model"] == STRONG
    assert sent["reasoning_effort"] == "high"
    assert sent["temperature"] == 0.3
    assert sent["include_reasoning"] is False
    assert sent["stream"] is True
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_each_stage_gets_its_model_and_effort():
    provider = GroqProvider()
    for stage, (model, effort) in config.GROQ_STAGES.items():
        staged = provider.for_stage(stage)
        assert (staged.model, staged.reasoning_effort) == (model, effort)
    assert provider.for_stage("classify").model == CHEAP
    assert provider.for_stage("answer").model == STRONG
    assert provider.for_stage("not-a-stage").model == config.GROQ_MODEL
    assert (provider.model, provider.reasoning_effort) == (config.GROQ_MODEL, config.GROQ_REASONING_EFFORT), \
        "for_stage changed the original"


def test_a_staged_copy_keeps_the_typed_key():
    assert GroqProvider(api_key="typed").for_stage("classify").api_key == "typed"


def test_rate_limited_model_falls_through_to_the_next(fake):
    client = fake({
        STRONG: [status_error(groq.RateLimitError, 429, retry_after=7)],
        CHEAP: [[chunk(content="from the cheap model")]],
    })
    assert "".join(GroqProvider().stream("s", "q")) == "from the cheap model"
    assert [r["model"] for r in client.requests] == [STRONG, CHEAP]
    assert client.slept == [], "waited although another model was free"


def test_waits_as_long_as_asked_then_gives_up_with_a_reason(fake):
    limited = lambda: status_error(groq.RateLimitError, 429, retry_after=7)
    client = fake({STRONG: [limited(), limited()], CHEAP: [limited(), limited()]})
    with pytest.raises(ProviderError, match="rate limit"):
        list(GroqProvider().stream("s", "q"))
    assert client.slept == [7.0]


def test_the_wait_is_capped(fake):
    limited = lambda: status_error(groq.RateLimitError, 429, retry_after=3600)
    client = fake({STRONG: [limited(), limited()], CHEAP: [limited(), limited()]})
    with pytest.raises(ProviderError):
        list(GroqProvider().stream("s", "q"))
    assert client.slept == [config.GROQ_MAX_WAIT]


def test_a_rejected_key_is_not_retried(fake):
    client = fake({STRONG: [status_error(groq.AuthenticationError, 401)]})
    with pytest.raises(ProviderError, match="rejected the API key"):
        list(GroqProvider().stream("s", "q"))
    assert len(client.requests) == 1


def test_an_unknown_model_says_where_to_look(fake):
    fake({STRONG: [status_error(groq.NotFoundError, 404)]})
    with pytest.raises(ProviderError, match="GROQ_MODEL"):
        list(GroqProvider().stream("s", "q"))


def test_an_answer_lost_to_thinking_is_explained(fake):
    fake({STRONG: [[chunk(reasoning="thinking..."), chunk(usage=usage())]]})
    with pytest.raises(ProviderError, match="GROQ_MAX_TOKENS"):
        list(GroqProvider().stream("s", "q"))


def test_no_key_is_not_ready(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderNotReady, match="console.groq.com"):
        GroqProvider().check_ready()


def test_a_typed_key_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    assert GroqProvider(api_key=" typed ")._api_key() == "typed"


def test_groq_is_the_default_provider():
    assert config.PROVIDER == "groq"
    assert isinstance(llm.get_provider(), GroqProvider)
    assert llm.model_for("groq") == config.GROQ_MODEL


def test_the_setup_checker_reports_groq_ready(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    from utils import check

    ready = check.report_readiness()
    assert "groq" in ready
    assert "-> groq" in capsys.readouterr().out


@pytest.mark.roadmap("1.7")
def test_a_metered_stage_reports_its_usage_with_the_stage_and_cached_tokens(fake):
    billed = SimpleNamespace(prompt_tokens=100, completion_tokens=60,
                             completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
                             prompt_tokens_details=SimpleNamespace(cached_tokens=64))
    fake({CHEAP: [[chunk(content="ok"), chunk(usage=billed)]]})
    seen = []
    list(GroqProvider().metered(seen.append).for_stage("classify").stream("sys", "q"))
    assert seen == [{"model": CHEAP, "host": "groq", "prompt_tokens": 100, "cached_tokens": 64,
                     "completion_tokens": 60, "reasoning_tokens": 40, "stage": "classify"}]


# --- Bedrock as the fallback for gpt-oss-120b (NEO D10) ----------------------------------

TWIN = config.BEDROCK_TWINS[STRONG]


class FakeBedrock(FakeGroq):
    """The OpenAI SDK's client on Bedrock: a list streams, anything else is the response."""

    def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.script[kwargs["model"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return iter(outcome) if isinstance(outcome, list) else outcome


def openai_error(cls, code):
    response = httpx.Response(code, request=httpx.Request("POST", config.BEDROCK_BASE_URL))
    return cls(f"error {code}", response=response, body=None)


def reply(content, usage_=None):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage_)


@pytest.fixture
def bedrock(fake, monkeypatch):
    """Groq (as `fake`) and Bedrock together, with a Bedrock key set."""
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "bedrock-test-key")

    def install(groq_script, bedrock_script):
        groq_client = fake(groq_script)
        client = FakeBedrock(bedrock_script)
        client.slept = groq_client.slept
        client.groq = groq_client
        monkeypatch.setattr(GroqProvider, "_bedrock_client", lambda self: client)
        return client
    return install


def test_a_rate_limited_120b_goes_to_bedrock_before_the_cheap_model(bedrock):
    client = bedrock({STRONG: [status_error(groq.RateLimitError, 429, retry_after=3600)], CHEAP: []},
                     {TWIN: [[chunk(content="from Bedrock"), chunk(usage=usage(prompt=90, completion=20))]]})
    provider = GroqProvider()
    assert "".join(provider.stream("sys", "q")) == "from Bedrock"
    assert [r["model"] for r in client.groq.requests] == [STRONG]
    sent = client.requests[0]
    assert sent["model"] == TWIN and sent["reasoning_effort"] == config.GROQ_REASONING_EFFORT
    assert "include_reasoning" not in sent, "a Groq-only field"
    assert sent["stream_options"] == {"include_usage": True}
    assert provider.last_usage["host"] == "bedrock" and provider.last_usage["model"] == TWIN
    assert client.slept == [], "the app never waits while Bedrock is free"


def too_large():
    return status_error(groq.APIStatusError, 413)


def test_a_request_too_large_for_groq_goes_to_bedrock(bedrock):
    """Groq's free tier refuses an answer prompt over its tokens a minute with a 413, not a 429."""
    import schemas

    client = bedrock({STRONG: [too_large(), too_large()], CHEAP: []},
                     {TWIN: [[chunk(content="from Bedrock")], reply('{"question": "What was Apple revenue?"}')]})
    assert "".join(GroqProvider().stream("s", "q")) == "from Bedrock"
    assert GroqProvider().complete_structured("s", "q", schemas.RewriteResult).question == "What was Apple revenue?"
    assert client.slept == []


def test_too_large_everywhere_says_so_and_is_not_asked_again(fake):
    client = fake({STRONG: [too_large()], CHEAP: [too_large()]})
    with pytest.raises(ProviderError, match="too long for Groq"):
        list(GroqProvider().stream("s", "q"))
    assert len(client.requests) == 2 and client.slept == []


def test_a_busy_bedrock_is_still_tried_again_when_groq_finds_it_too_large(bedrock):
    bedrock({STRONG: [too_large(), too_large()], CHEAP: [too_large()]},
            {TWIN: [openai_error(openai.InternalServerError, 503), [chunk(content="second time")]]})
    assert "".join(GroqProvider().stream("s", "q")) == "second time"


def test_a_structured_reply_on_bedrock_asks_for_the_schema_in_the_prompt(bedrock):
    """Bedrock does not enforce `response_format`, and with it gpt-oss broke the JSON."""
    import schemas
    from backend.providers.base import schema_instruction

    client = bedrock({STRONG: [status_error(groq.RateLimitError, 429, retry_after=3600)]},
                     {TWIN: [reply('{"question": "What was Apple revenue in FY2025?"}',
                                   usage(prompt=50, completion=10))]})
    provider = GroqProvider(temperature=0.0)
    got = provider.complete_structured("sys", "q", schemas.RewriteResult)
    assert got.question == "What was Apple revenue in FY2025?"
    sent, groq_sent = client.requests[0], client.groq.requests[0]
    assert groq_sent["response_format"]["json_schema"]["strict"] is True, "Groq keeps strict mode"
    assert groq_sent["messages"][0]["content"] == "sys"
    assert "response_format" not in sent
    assert sent["messages"][0]["content"] == "sys\n\n" + schema_instruction(schemas.RewriteResult)
    assert (sent["temperature"], sent["reasoning_effort"]) == (0.0, groq_sent["reasoning_effort"])


def test_both_models_have_a_twin_and_only_with_a_key(monkeypatch):
    monkeypatch.setattr(config, "GROQ_FALLBACK_MODELS", [CHEAP])
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "k")
    cheap_twin = config.BEDROCK_TWINS[CHEAP]
    assert cheap_twin == "openai.gpt-oss-20b"
    assert GroqProvider().candidates() == [("groq", STRONG), ("bedrock", TWIN), ("groq", CHEAP)]
    assert GroqProvider().for_stage("classify").candidates() == [("groq", CHEAP), ("bedrock", cheap_twin)]
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR)
    assert GroqProvider().candidates() == [("groq", STRONG), ("groq", CHEAP)]
    assert GroqProvider().for_stage("classify").candidates() == [("groq", CHEAP)]


def test_a_rate_limited_20b_stage_goes_to_its_bedrock_twin(bedrock):
    """Groq's free day is 100 requests on 20b: past it, facets and classify go to Bedrock."""
    cheap_twin = config.BEDROCK_TWINS[CHEAP]
    client = bedrock({CHEAP: [status_error(groq.RateLimitError, 429, retry_after=3600)]},
                     {cheap_twin: [[chunk(content="from Bedrock"), chunk(usage=usage(prompt=40, completion=9))]]})
    provider = GroqProvider().for_stage("facets")
    assert "".join(provider.stream("sys", "q")) == "from Bedrock"
    assert client.requests[0]["model"] == cheap_twin and client.requests[0]["reasoning_effort"] == "low"
    assert provider.last_usage["host"] == "bedrock" and client.slept == []


def test_each_host_setting_forces_only_its_own_model(monkeypatch):
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "k")
    monkeypatch.setattr(config, "ANSWER_HOST", "bedrock")
    assert GroqProvider().candidates() == [("bedrock", TWIN)]
    assert GroqProvider().for_stage("facets").candidates()[0] == ("groq", CHEAP), "--answer-host leaves 20b on Groq"
    monkeypatch.setattr(config, "ANSWER_HOST", None)
    monkeypatch.setattr(config, "CHEAP_HOST", "bedrock")
    assert GroqProvider().for_stage("facets").candidates() == [("bedrock", config.BEDROCK_TWINS[CHEAP])]
    assert GroqProvider().candidates()[0] == ("groq", STRONG)
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR)
    with pytest.raises(ProviderError, match="CHEAP_HOST is Bedrock"):
        GroqProvider().for_stage("facets").candidates()


def test_the_eval_waits_out_a_per_minute_limit_on_groq(bedrock, monkeypatch):
    monkeypatch.setattr(config, "BEDROCK_AFTER_WAIT", config.GROQ_MAX_WAIT)
    client = bedrock({STRONG: [status_error(groq.RateLimitError, 429, retry_after=7), [chunk(content="groq")]]},
                     {TWIN: []})
    assert "".join(GroqProvider().stream("s", "q")) == "groq"
    assert client.slept == [7.0] and client.requests == []


def test_the_eval_sends_the_daily_cap_to_bedrock_at_once(bedrock, monkeypatch):
    monkeypatch.setattr(config, "BEDROCK_AFTER_WAIT", config.GROQ_MAX_WAIT)
    client = bedrock({STRONG: [status_error(groq.RateLimitError, 429, retry_after=3600)]},
                     {TWIN: [[chunk(content="bedrock")]]})
    assert "".join(GroqProvider().stream("s", "q")) == "bedrock"
    assert client.slept == []


def test_short_waits_are_capped_then_bedrock_takes_the_call(bedrock, monkeypatch):
    monkeypatch.setattr(config, "BEDROCK_AFTER_WAIT", config.GROQ_MAX_WAIT)
    limited = lambda: status_error(groq.RateLimitError, 429, retry_after=7)
    client = bedrock({STRONG: [limited() for _ in range(config.GROQ_SHORT_WAITS + 1)]},
                     {TWIN: [[chunk(content="bedrock")]]})
    assert "".join(GroqProvider().stream("s", "q")) == "bedrock"
    assert client.slept == [7.0] * config.GROQ_SHORT_WAITS


def test_an_expired_bedrock_key_is_explained(bedrock):
    import openai

    bedrock({STRONG: [status_error(groq.RateLimitError, 429, retry_after=3600)]},
            {TWIN: [openai_error(openai.PermissionDeniedError, 403)]})
    with pytest.raises(ProviderError, match="Bedrock rejected AWS_BEARER_TOKEN_BEDROCK"):
        list(GroqProvider().stream("s", "q"))


def test_a_busy_bedrock_is_named_when_everything_gives_up(bedrock, monkeypatch):
    import openai

    monkeypatch.setattr(config, "GROQ_FALLBACK_MODELS", [])
    limited = lambda: status_error(groq.RateLimitError, 429, retry_after=3600)
    bedrock({STRONG: [limited(), limited()]},
            {TWIN: [openai_error(openai.RateLimitError, 429), openai_error(openai.RateLimitError, 429)]})
    with pytest.raises(ProviderError, match=f"Bedrock rate limit reached on: {STRONG}, {TWIN} on Bedrock"):
        list(GroqProvider().stream("s", "q"))
