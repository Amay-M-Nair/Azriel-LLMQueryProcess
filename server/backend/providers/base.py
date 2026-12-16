"""The contract every answer provider implements.

A provider takes a system prompt and a user prompt, and yields the answer as
text arrives. That is the whole interface - everything else (retrieval,
chunking, the UI) is provider-independent.

`complete_structured` (ROADMAP 3.2) is the other half: a reply that must fit
one of the `schemas` replies, returned validated. Each provider uses its own
JSON-schema mode (Groq's strict `response_format`, Ollama's `format`); the
default here, for any other provider, puts the schema in the system prompt.
"""

import copy
import json
from abc import ABC, abstractmethod
from typing import Callable, Iterator, TypeVar

from pydantic import ValidationError

from schemas import Reply

R = TypeVar("R", bound=Reply)


class ProviderNotReady(RuntimeError):
    """Provider can't run yet - missing key, server not started, etc.

    The message is shown directly to the user, so it should say what to do.
    """


class ProviderError(RuntimeError):
    """The provider was reachable but the request failed."""


class OutOfTokens(ProviderError):
    """The model spent its token budget before finishing: usually still thinking.

    A ProviderError, so callers that fall back on a failed call still do. A
    caller can catch it on its own and ask again at a lower effort.
    """


class InvalidReply(ProviderError):
    """The model replied, but not in the shape its schema asks for.

    A ProviderError, so every caller that already falls back on a failed call
    falls back on this too. It keeps what 3.3 needs to ask again: the reply
    as sent and pydantic's account of what is wrong with it.
    """

    def __init__(self, schema: type[Reply], raw: str, error: ValidationError):
        self.schema = schema
        self.raw = raw
        self.error = error
        problems = "; ".join(e["msg"] for e in error.errors(include_url=False))
        super().__init__(f"the model's {schema.__name__} did not validate: {problems}")


def validate_reply(schema: type[R], raw: str, sources: int | None = None) -> R:
    """`schema.parse`, failing as InvalidReply."""
    try:
        return schema.parse(raw, sources=sources)
    except ValidationError as error:
        raise InvalidReply(schema, raw, error) from error


def schema_instruction(schema: type[Reply]) -> str:
    """The schema written into a prompt, for providers with no schema mode."""
    return ("Reply with one JSON object and nothing else - no prose, no code fences - "
            "matching this JSON schema:\n" + json.dumps(schema.response_schema()))


class Provider(ABC):
    name: str = "provider"
    #: Human-readable note shown in the UI (cost, privacy, etc.)
    note: str = ""
    #: Environment variable the key is normally read from. None means this
    #: provider needs no key at all, and the UI should not ask for one.
    key_variable: str | None = None

    @property
    def needs_key(self) -> bool:
        return self.key_variable is not None

    @abstractmethod
    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Yield the answer in pieces as it is generated."""

    @abstractmethod
    def check_ready(self) -> None:
        """Raise ProviderNotReady if this provider cannot run right now."""

    def complete(self, system: str, prompt: str) -> str:
        """The whole answer as one string, for callers that cannot stream.

        Classification and rewriting need the complete reply before they can
        act on it, so streaming buys them nothing.
        """
        return "".join(self.stream(system, prompt))

    def complete_structured(self, system: str, prompt: str, schema: type[R],
                            sources: int | None = None) -> R:
        """A reply that fits `schema`, validated. Raises InvalidReply if it does not.

        `sources` is how many numbered excerpts the prompt holds, for an
        `Answer` (see `schemas`). Not streamed: a reply is only usable once it
        is whole, and Groq's strict mode sends it whole anyway.

        This default asks for the JSON in the system prompt and hopes. A
        provider with a schema mode overrides it.
        """
        raw = self.complete(f"{system}\n\n{schema_instruction(schema)}", prompt)
        return validate_reply(schema, raw, sources)

    def complete_validated(self, system: str, prompt: str, schema: type[R],
                           sources: int | None = None, retries: int | None = None) -> R:
        """`complete_structured`, asking again when the reply does not validate (ROADMAP 3.3).

        The model is shown its own reply and what was wrong with it, up to
        `retries` times (`config.STRUCTURED_RETRIES`). Every invalid reply is
        reported to `invalid_sink`, retried or not: the count is what 3.3
        measures. Raises the last InvalidReply when no attempt validated.
        """
        from utils import config, prompts

        retries = config.STRUCTURED_RETRIES if retries is None else retries
        asking = prompt
        for attempt in range(retries + 1):
            try:
                return self.complete_structured(system, asking, schema, sources)
            except InvalidReply as invalid:
                again = attempt < retries
                self._report_invalid({"schema": schema.__name__, "attempt": attempt + 1,
                                      "retried": again, "error": str(invalid)})
                if not again:
                    raise
                asking = prompts.retry_prompt(prompt, invalid.raw, str(invalid))
        raise AssertionError("unreachable")

    def for_stage(self, stage: str) -> "Provider":
        """This provider, configured for one pipeline stage.

        Stages are "classify", "rewrite", "answer", "decompose", "claims".
        A provider with one model and no per-stage settings returns itself;
        Groq returns a copy on the stage's model and reasoning effort.
        """
        return self

    #: Token counts from the most recent call, when the provider reports them:
    #: {"model", "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"}.
    last_usage: dict | None = None
    #: The pipeline stage this copy is configured for (see `for_stage`).
    stage: str = "default"
    #: Called with each call's usage and stage, on a metered copy.
    usage_sink: Callable[[dict], None] | None = None
    #: Called with each reply that did not validate, on a metered copy (3.3).
    invalid_sink: Callable[[dict], None] | None = None

    def metered(self, sink: Callable[[dict], None],
                invalid: Callable[[dict], None] | None = None) -> "Provider":
        """A copy that reports every call's usage to `sink`, stages included,
        and every reply that did not validate to `invalid`.

        A copy, so a provider shared between questions never mixes their costs.
        """
        meter = copy.copy(self)
        meter.usage_sink = sink
        meter.invalid_sink = invalid
        return meter

    def _report_usage(self, usage: dict) -> None:
        self.last_usage = usage
        if self.usage_sink is not None:
            self.usage_sink(usage | {"stage": self.stage})

    def _report_invalid(self, event: dict) -> None:
        if self.invalid_sink is not None:
            self.invalid_sink(event | {"stage": self.stage})

    def is_ready(self) -> bool:
        try:
            self.check_ready()
            return True
        except ProviderNotReady:
            return False
