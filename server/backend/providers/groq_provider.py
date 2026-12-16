"""Groq - OpenAI's open-weight gpt-oss models, served fast.

Get a key at https://console.groq.com/keys and put it in .env as GROQ_API_KEY.

gpt-oss is a reasoning model: it thinks before it answers, and how hard is
set per request with `reasoning_effort`. The thinking is never streamed as
answer text - `include_reasoning=False` asks Groq not to send it at all - but
it is billed, so its token count is kept in `last_usage` for the cost log.

Each pipeline stage can run on its own model and effort (`for_stage`), which
is what lets the small structured jobs go to gpt-oss-20b at low effort while
answers go to gpt-oss-120b.

When Groq rate-limits gpt-oss-120b, the same model on AWS Bedrock takes the
call before any smaller Groq model does (NEO D10, `candidates`). Bedrock's
OpenAI-compatible endpoint takes nearly the same request: the client, the
error types and two Groq-only fields differ, and a structured reply's schema
goes in the system prompt, since Bedrock does not enforce `response_format`.
Each call's usage names its host.
"""

from __future__ import annotations

import copy
import os
import time
from typing import Iterator

from backend.providers.base import (
    R, OutOfTokens, Provider, ProviderError, ProviderNotReady, schema_instruction, validate_reply,
)
from utils import config

ENV_VAR = "GROQ_API_KEY"
BEDROCK_ENV_VAR = "AWS_BEARER_TOKEN_BEDROCK"
GROQ, BEDROCK = "groq", "bedrock"
HOST_NAMES = {GROQ: "Groq", BEDROCK: "Bedrock"}

# Worth trying again, possibly on another model: rate limited, or overloaded.
RETRYABLE_CODES = {429, 498, 500, 502, 503}


class _ModelUnavailable(Exception):
    """Internal: this model is busy or rate limited; another one might work."""

    def __init__(self, model: str, cause: Exception, host: str = GROQ):
        self.model = model
        self.host = host
        self.cause = cause
        self.code = getattr(cause, "status_code", None)
        self.retry_after = retry_after_seconds(cause)

    @property
    def label(self) -> str:
        return self.model if self.host == GROQ else f"{self.model} on {HOST_NAMES[self.host]}"


def retry_after_seconds(exc) -> float | None:
    """How long Groq asked us to wait, from the `retry-after` header."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _sdk(host: str):
    """The SDK whose errors a call on `host` raises. Imported late: the openai
    SDK is only needed once Bedrock is actually called."""
    if host == GROQ:
        import groq
        return groq
    import openai
    return openai


class GroqProvider(Provider):
    name = "groq"
    note = ("gpt-oss on Groq. Your question and excerpts are sent to Groq, and to AWS "
            "Bedrock when Groq is rate limited and a Bedrock key is set.")
    key_variable = ENV_VAR

    def __init__(
        self,
        model: str = config.GROQ_MODEL,
        api_key: str | None = None,
        reasoning_effort: str = config.GROQ_REASONING_EFFORT,
        temperature: float = config.GROQ_TEMPERATURE,
        max_tokens: int = config.GROQ_MAX_TOKENS,
    ):
        self.model = model
        # A key passed in wins over the environment: someone typed it into
        # this session on purpose.
        self.api_key = (api_key or "").strip() or None
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_usage = None

    # --- configuration ---------------------------------------------------

    def for_stage(self, stage: str) -> "GroqProvider":
        model, effort = config.GROQ_STAGES.get(
            stage, (config.GROQ_MODEL, config.GROQ_REASONING_EFFORT)
        )
        staged = copy.copy(self)
        staged.model, staged.reasoning_effort, staged.last_usage = model, effort, None
        staged.temperature = config.GROQ_STAGE_TEMPERATURES.get(stage, self.temperature)
        staged.stage = stage
        return staged

    def _api_key(self) -> str:
        key = self.api_key or os.environ.get(ENV_VAR)
        if key:
            return key
        raise ProviderNotReady(
            "No Groq API key found. Get one at https://console.groq.com/keys, "
            "then put it in your .env file as GROQ_API_KEY=... and restart."
        )

    def check_ready(self) -> None:
        self._api_key()

    def _client(self):
        from groq import Groq

        # Retries are done here rather than by the SDK, so a rate-limited
        # model can fall through to the next one instead of waiting.
        return Groq(api_key=self._api_key(), max_retries=0)

    def _bedrock_client(self):
        from openai import OpenAI

        return OpenAI(api_key=os.environ.get(BEDROCK_ENV_VAR, ""), base_url=config.BEDROCK_BASE_URL,
                      max_retries=0, timeout=config.BEDROCK_TIMEOUT)

    def candidates(self) -> list[tuple[str, str]]:
        """(host, model) in the order tried, without duplicates: this model on
        Groq; the same model on Bedrock, when it has a twin and a Bedrock key is
        set (NEO D10); then the Groq fallbacks. `config.ANSWER_HOST` (the answer
        model) and `config.CHEAP_HOST` (the cheap model) set to "bedrock" ask
        that model on Bedrock alone."""
        twin = config.BEDROCK_TWINS.get(self.model)
        setting = ("ANSWER_HOST" if self.model == config.GROQ_MODEL
                   else "CHEAP_HOST" if self.model == config.GROQ_CHEAP_MODEL else None)
        if twin and setting and getattr(config, setting) == BEDROCK:
            if not os.environ.get(BEDROCK_ENV_VAR):
                raise ProviderError(f"{setting} is Bedrock but {BEDROCK_ENV_VAR} is not set")
            return [(BEDROCK, twin)]
        found = [(GROQ, self.model)]
        if twin and os.environ.get(BEDROCK_ENV_VAR):
            found.append((BEDROCK, twin))
        found += [(GROQ, model) for model in config.GROQ_FALLBACK_MODELS]
        return list(dict.fromkeys(found))

    def _wait_out(self, host: str, model: str, busy: _ModelUnavailable, waits: int) -> bool:
        """Sleep through a short Groq rate limit rather than move on, and say so.

        Only for this model while its Bedrock twin is next in line, and only
        for a wait no longer than BEDROCK_AFTER_WAIT: the per-minute limit
        passes in seconds, the daily cap does not. With the eval's setting, a
        run stays on Groq for as long as Groq can serve it.
        """
        if (host != GROQ or model != self.model or busy.code != 429 or busy.retry_after is None
                or busy.retry_after > config.BEDROCK_AFTER_WAIT or waits >= config.GROQ_SHORT_WAITS
                or not any(h == BEDROCK for h, _ in self.candidates())):
            return False
        time.sleep(busy.retry_after)
        return True

    # --- calling ---------------------------------------------------------

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        busy: list[str] = []
        last: _ModelUnavailable | None = None

        for round_number in range(config.GROQ_RETRY_ROUNDS):
            if round_number:
                asked = last.retry_after if last else None
                time.sleep(min(asked or config.GROQ_RETRY_BACKOFF * round_number,
                               config.GROQ_MAX_WAIT))
            for host, model in self.candidates():
                waits = 0
                while True:
                    try:
                        yield from self._stream_one(host, model, system, prompt)
                        return
                    except _ModelUnavailable as exc:
                        # Nothing was emitted yet, so waiting or another model is safe.
                        if self._wait_out(host, model, exc, waits):
                            waits += 1
                            continue
                        busy.append(exc.label)
                        last = exc
                        break

        raise _gave_up(busy, last)

    def complete_structured(self, system: str, prompt: str, schema: type[R],
                            sources: int | None = None) -> R:
        """A reply in Groq's strict structured-output mode (ROADMAP 3.2).

        Strict mode is constrained decoding: gpt-oss can only produce JSON
        that fits the schema, so a reply fails validation only on what the
        schema cannot say (excerpt numbers, a decline with no reason). Not
        streamed: Groq's docs say structured outputs do not stream, and a
        "stream" of one arrives as a single chunk (NEO, 3.1). The retries and
        the model fallback are the same as for `stream`. On Bedrock the schema
        goes in the system prompt instead (NEO D10).
        """
        response_format = {"type": "json_schema", "json_schema": {
            "name": schema.schema_name(), "schema": schema.response_schema(), "strict": True}}
        busy: list[str] = []
        last: _ModelUnavailable | None = None

        for round_number in range(config.GROQ_RETRY_ROUNDS):
            if round_number:
                asked = last.retry_after if last else None
                time.sleep(min(asked or config.GROQ_RETRY_BACKOFF * round_number,
                               config.GROQ_MAX_WAIT))
            for host, model in self.candidates():
                # Bedrock takes `response_format` but does not enforce it, and with
                # it gpt-oss broke the JSON on 3 of 5 golden questions; with the
                # schema in the prompt instead, 25 of 25 validated (NEO D10).
                asked = (system, response_format) if host == GROQ else (
                    f"{system}\n\n{schema_instruction(schema)}", None)
                waits = 0
                while True:
                    try:
                        raw = self._complete_one(host, model, asked[0], prompt, asked[1])
                    except _ModelUnavailable as exc:
                        if self._wait_out(host, model, exc, waits):
                            waits += 1
                            continue
                        busy.append(exc.label)
                        last = exc
                        break
                    return validate_reply(schema, raw, sources)

        raise _gave_up(busy, last)

    def _create(self, host: str, model: str, system: str, prompt: str, **extra):
        """One chat-completions request on `host`. Groq's SDK and OpenAI's take
        the same request, but for two fields only one of them knows."""
        request = dict(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            max_completion_tokens=self.max_tokens,
            **extra,
        )
        if host == GROQ:
            request["include_reasoning"] = False
            return self._client().chat.completions.create(**request)
        # Bedrock keeps the thinking in its own field, never in `content`, and
        # sends a stream's usage only when asked.
        if request.get("stream"):
            request["stream_options"] = {"include_usage": True}
        return self._bedrock_client().chat.completions.create(**request)

    def _complete_one(self, host: str, model: str, system: str, prompt: str,
                      response_format: dict | None) -> str:
        sdk = _sdk(host)
        name = HOST_NAMES[host]
        extra = {"response_format": response_format} if response_format else {}

        try:
            response = self._create(host, model, system, prompt, **extra)
        except sdk.APIStatusError as exc:
            if exc.status_code in RETRYABLE_CODES:
                raise _ModelUnavailable(model, exc, host) from exc
            raise ProviderError(_explain(exc, model, host)) from exc
        except sdk.APIConnectionError as exc:
            raise _ModelUnavailable(model, exc, host) from exc

        self._record_usage(host, model, response)
        choice = (response.choices or [None])[0]
        text = getattr(getattr(choice, "message", None), "content", None) or ""
        if getattr(choice, "finish_reason", None) == "length":
            raise OutOfTokens(
                f"{name} stopped before the reply was complete: GROQ_MAX_TOKENS ran "
                "out. Raise it in utils/config.py, or lower the effort."
            )
        if not text.strip():
            raise OutOfTokens(
                f"{name} returned an empty reply. With a reasoning model this "
                "usually means GROQ_MAX_TOKENS ran out while it was still "
                "thinking - raise it in utils/config.py, or lower the effort."
            )
        return text

    def _stream_one(self, host: str, model: str, system: str, prompt: str) -> Iterator[str]:
        sdk = _sdk(host)
        name = HOST_NAMES[host]

        yielded = False
        try:
            chunks = self._create(host, model, system, prompt, stream=True)
            for chunk in chunks:
                self._record_usage(host, model, chunk)
                for choice in chunk.choices or []:
                    # `delta.reasoning` is the model thinking; never answer text.
                    text = getattr(choice.delta, "content", None)
                    if text:
                        yielded = True
                        yield text
        except sdk.APIStatusError as exc:
            if not yielded and exc.status_code in RETRYABLE_CODES:
                raise _ModelUnavailable(model, exc, host) from exc
            raise ProviderError(_explain(exc, model, host)) from exc
        except sdk.APIConnectionError as exc:
            if not yielded:
                raise _ModelUnavailable(model, exc, host) from exc
            raise ProviderError(f"Lost the connection to {name} mid-answer: {exc}") from exc

        if not yielded:
            raise ProviderError(
                f"{name} returned an empty answer. With a reasoning model this "
                "usually means GROQ_MAX_TOKENS ran out while it was still "
                "thinking - raise it in utils/config.py, or lower the effort."
            )

    def _record_usage(self, host: str, model: str, chunk) -> None:
        """Usage comes on the final chunk, under `usage` (or Groq's `x_groq.usage`).
        Bedrock reports neither cached nor reasoning tokens: those count as 0."""
        usage = getattr(chunk, "usage", None) or getattr(
            getattr(chunk, "x_groq", None), "usage", None
        )
        if usage is None:
            return
        details = getattr(usage, "completion_tokens_details", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        self._report_usage({
            "model": model,
            "host": host,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "cached_tokens": getattr(prompt_details, "cached_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0,
        })


def _gave_up(busy: list[str], last: "_ModelUnavailable | None") -> ProviderError:
    """The error once every model was busy on every round."""
    tried = ", ".join(dict.fromkeys(busy))
    name = HOST_NAMES[last.host] if last is not None else "Groq"
    if last is not None and last.code == 429:
        return ProviderError(
            f"{name} rate limit reached on: {tried}. Wait a minute and try "
            "again, or switch the provider."
        )
    return ProviderError(f"{name} is unavailable right now ({tried}). Try again shortly.")


def _explain(exc, model: str, host: str = GROQ) -> str:
    """Turn the common API errors into something actionable."""
    code = getattr(exc, "status_code", None)
    message = getattr(exc, "message", None) or str(exc)
    if host == BEDROCK:
        if code == 404:
            return (f"Bedrock does not serve the model {model!r} ({message}). "
                    "Check BEDROCK_TWINS in utils/config.py.")
        if code in (401, 403):
            return (f"Bedrock rejected {BEDROCK_ENV_VAR}: {message}. Bedrock API keys "
                    "expire; make a new one in the Bedrock console.")
        return f"Bedrock request failed: {message}"
    if code == 404:
        return (
            f"Groq does not serve the model {model!r} ({message}). Check the "
            "model list at https://console.groq.com/docs/models and set "
            "GROQ_MODEL in utils/config.py."
        )
    if code in (401, 403):
        return f"Groq rejected the API key: {message}"
    if code == 413:
        return "The question and excerpts were too long for Groq's request limit."
    return f"Groq request failed: {message}"
