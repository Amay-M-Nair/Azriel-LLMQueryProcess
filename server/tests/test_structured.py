"""Structured completion (ROADMAP 3.2): a reply that fits a schema, from each provider.

No network. Groq's SDK client and Ollama's HTTP endpoint are replaced by fakes
that record the request and play back a reply shaped like the real one.
"""

import io
import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from backend import llm
from backend.providers import groq_provider, ollama
from backend.providers.base import InvalidReply, Provider, ProviderError, schema_instruction
from backend.providers.groq_provider import GroqProvider
from backend.providers.ollama import OllamaProvider
from schemas import Answer, IntentResult, RewriteResult
from utils import config

pytestmark = pytest.mark.roadmap("3.2")

STRONG, CHEAP = config.GROQ_MODEL, config.GROQ_CHEAP_MODEL
INTENT = '{"intent": "document_query", "requires_retrieval": true}'
ANSWER = json.dumps({"claims": [{"text": "Net sales were $478,834 million.", "citations": [1]}],
                     "declined": False, "decline_reason": None})


# --- Groq -----------------------------------------------------------------------

def completion(content, finish="stop", usage=None):
    usage = usage or SimpleNamespace(prompt_tokens=50, completion_tokens=20,
                                     completion_tokens_details=SimpleNamespace(reasoning_tokens=12),
                                     prompt_tokens_details=SimpleNamespace(cached_tokens=0))
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=usage, x_groq=None)


def status_error(cls, code, retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))
    return cls(f"error {code}", response=response, body=None)


class FakeGroq:
    def __init__(self, script):
        self.script = script          # model -> list of (completion | exception)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.script[kwargs["model"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def fake(monkeypatch):
    slept = []
    monkeypatch.setattr(groq_provider.time, "sleep", slept.append)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")
    # Groq alone: .env may hold a real Bedrock key (NEO D10), never used by a test.
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR, raising=False)
    monkeypatch.setattr(GroqProvider, "_bedrock_client", lambda self: pytest.fail("Bedrock was called"))

    def install(script):
        client = FakeGroq(script)
        client.slept = slept
        monkeypatch.setattr(GroqProvider, "_client", lambda self: client)
        return client
    return install


def test_groq_sends_the_strict_schema_and_returns_the_validated_reply(fake):
    client = fake({CHEAP: [completion(INTENT)]})
    got = GroqProvider().for_stage("classify").complete_structured("sys", "q", IntentResult)
    assert got == IntentResult(intent="document_query", requires_retrieval=True)

    sent = client.requests[0]
    assert sent["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "intent_result", "schema": IntentResult.response_schema(), "strict": True}}
    assert "stream" not in sent, "structured outputs do not stream on Groq"
    assert sent["model"] == CHEAP and sent["reasoning_effort"] == "low" and sent["temperature"] == 0.0
    assert sent["include_reasoning"] is False
    assert sent["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]


def test_groq_answers_are_held_to_the_questions_excerpts(fake):
    fake({STRONG: [completion(ANSWER), completion(ANSWER)]})
    answering = GroqProvider().for_stage("answer")
    assert answering.complete_structured("s", "q", Answer, sources=5).cited == [1]
    with pytest.raises(InvalidReply, match="no excerpts to cite"):
        answering.complete_structured("s", "q", Answer, sources=0)


def test_an_invalid_reply_keeps_what_a_retry_needs(fake):
    bad = '{"claims": [], "declined": true, "decline_reason": null}'
    fake({STRONG: [completion(bad)]})
    with pytest.raises(InvalidReply) as caught:
        GroqProvider().complete_structured("s", "q", Answer, sources=5)
    assert caught.value.raw == bad
    assert caught.value.schema is Answer
    assert "must say what the excerpts do not cover" in str(caught.value)
    assert isinstance(caught.value, ProviderError), "callers that fall back on ProviderError still do"


def test_groq_usage_is_metered_with_its_stage(fake):
    fake({CHEAP: [completion(INTENT)]})
    seen = []
    GroqProvider().metered(seen.append).for_stage("classify").complete_structured("s", "q", IntentResult)
    assert seen == [{"model": CHEAP, "host": "groq", "prompt_tokens": 50, "cached_tokens": 0,
                     "completion_tokens": 20, "reasoning_tokens": 12, "stage": "classify"}]


def test_a_rate_limited_model_falls_through_to_the_next(fake):
    client = fake({STRONG: [status_error(groq.RateLimitError, 429, retry_after=7)],
                   CHEAP: [completion(ANSWER)]})
    assert GroqProvider().complete_structured("s", "q", Answer, sources=1).cited == [1]
    assert [r["model"] for r in client.requests] == [STRONG, CHEAP]
    assert client.slept == []
    assert all(r["response_format"]["json_schema"]["strict"] for r in client.requests)


def test_groq_waits_then_gives_up_with_a_reason(fake):
    limited = lambda: status_error(groq.RateLimitError, 429, retry_after=7)
    client = fake({STRONG: [limited(), limited()], CHEAP: [limited(), limited()]})
    with pytest.raises(ProviderError, match="rate limit"):
        GroqProvider().complete_structured("s", "q", IntentResult)
    assert client.slept == [7.0]


def test_a_rejected_request_is_not_retried(fake):
    client = fake({STRONG: [status_error(groq.AuthenticationError, 401)]})
    with pytest.raises(ProviderError, match="rejected the API key"):
        GroqProvider().complete_structured("s", "q", IntentResult)
    assert len(client.requests) == 1


@pytest.mark.parametrize("reply, says", [
    (completion('{"intent": "gen', finish="length"), "ran out"),
    (completion(""), "empty reply"),
    (completion(None), "empty reply"),
])
def test_a_reply_lost_to_the_token_limit_is_explained(fake, reply, says):
    fake({STRONG: [reply]})
    with pytest.raises(ProviderError, match=says) as caught:
        GroqProvider().complete_structured("s", "q", IntentResult)
    assert not isinstance(caught.value, InvalidReply), "asking again would not help"


def test_streaming_is_unchanged(fake):
    """3.2 adds a call; the streamed answer path sends no schema."""
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"))], usage=None, x_groq=None)
    client = fake({STRONG: [iter([chunk])]})
    assert "".join(GroqProvider().stream("s", "q")) == "ok"
    assert "response_format" not in client.requests[0]


# --- Ollama ---------------------------------------------------------------------

@pytest.fixture
def ollama_reply(monkeypatch):
    monkeypatch.setattr(OllamaProvider, "check_ready", lambda self: None)
    sent = []

    def install(body: dict):
        def urlopen(request, timeout=None):
            sent.append(json.loads(request.data))
            return io.BytesIO(json.dumps(body).encode())
        monkeypatch.setattr(ollama.urllib.request, "urlopen", urlopen)
        return sent
    return install


def test_ollama_sends_the_schema_as_format(ollama_reply):
    sent = ollama_reply({"message": {"role": "assistant", "content": '{"question": "Apple net sales 2025?"}'},
                         "done": True})
    got = OllamaProvider().complete_structured("Rewrite it.", "q", RewriteResult)
    assert got.question == "Apple net sales 2025?"
    assert sent[0]["format"] == RewriteResult.response_schema()
    assert sent[0]["stream"] is False
    assert sent[0]["messages"][0]["content"].startswith("Rewrite it.")
    assert schema_instruction(RewriteResult) in sent[0]["messages"][0]["content"]


def test_ollama_invalid_and_failed_replies(ollama_reply):
    ollama_reply({"message": {"content": '{"question": ""}'}, "done": True})
    with pytest.raises(InvalidReply, match="empty"):
        OllamaProvider().complete_structured("s", "q", RewriteResult)
    ollama_reply({"error": "model not found"})
    with pytest.raises(ProviderError, match="model not found"):
        OllamaProvider().complete_structured("s", "q", RewriteResult)


# --- The default, for any other provider ----------------------------------------

class Scripted(Provider):
    """A provider with no schema mode: it streams whatever it is given."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def stream(self, system, prompt):
        self.calls.append((system, prompt))
        yield self.reply

    def check_ready(self):
        pass


def test_the_default_puts_the_schema_in_the_prompt():
    provider = Scripted(INTENT)
    assert provider.complete_structured("Classify.", "q", IntentResult).intent == "document_query"
    system, prompt = provider.calls[0]
    assert system == "Classify.\n\n" + schema_instruction(IntentResult) and prompt == "q"
    assert json.dumps(IntentResult.response_schema()) in system


def test_the_default_refuses_what_does_not_fit():
    with pytest.raises(InvalidReply):
        Scripted("```json\n" + INTENT + "\n```").complete_structured("s", "q", IntentResult)


def test_every_registered_provider_has_a_schema_mode():
    """Groq and Ollama each override the default with their own."""
    for name, cls in llm.PROVIDERS.items():
        assert cls.complete_structured is not Provider.complete_structured, f"{name} has no schema mode"
