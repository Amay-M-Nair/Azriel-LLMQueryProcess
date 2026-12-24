"""What the pipeline asks of a model provider: a reply that fits a schema, validated."""

import copy
import json
from abc import ABC, abstractmethod
from typing import Callable, TypeVar

from pydantic import ValidationError

from schemas import Reply
from utils import config, prompts

R = TypeVar("R", bound=Reply)


class ProviderNotReady(RuntimeError):
    """A missing key or setting. The message is shown to the user, so it says what to do."""


class ProviderError(RuntimeError):
    """The provider was reachable but the request failed."""


class OutOfTokens(ProviderError):
    """The model spent its tokens thinking. A caller can ask again at a lower effort."""


class InvalidReply(ProviderError):
    """The model replied, but not in the shape asked for. Keeps the reply and what is wrong, to ask again."""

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
    """The schema written into a prompt, for a host with no schema mode."""
    return ("Reply with one JSON object and nothing else - no prose, no code fences - "
            "matching this JSON schema:\n" + json.dumps(schema.response_schema()))


class Provider(ABC):
    #: The pipeline stage this copy is configured for (`for_stage`).
    stage: str = "default"
    #: Token counts of the most recent call.
    last_usage: dict | None = None
    #: On a metered copy: called with each call's usage, and with each reply that did not validate.
    usage_sink: Callable[[dict], None] | None = None
    invalid_sink: Callable[[dict], None] | None = None

    @abstractmethod
    def complete_structured(self, system: str, prompt: str, schema: type[R], sources: int | None = None) -> R:
        """A reply that fits `schema`, or InvalidReply. `sources` is how many numbered excerpts the prompt holds."""

    def complete_validated(self, system: str, prompt: str, schema: type[R], sources: int | None = None) -> R:
        """`complete_structured`, showing the model its reply and what was wrong when it does not validate.
        Raises the last InvalidReply when no attempt validated."""
        asking = prompt
        for attempt in range(config.STRUCTURED_RETRIES + 1):
            try:
                return self.complete_structured(system, asking, schema, sources)
            except InvalidReply as invalid:
                again = attempt < config.STRUCTURED_RETRIES
                self._report_invalid({"schema": schema.__name__, "attempt": attempt + 1,
                                      "retried": again, "error": str(invalid)})
                if not again:
                    raise
                asking = prompts.retry_prompt(prompt, invalid.raw, str(invalid))
        raise AssertionError("unreachable")

    def for_stage(self, stage: str) -> "Provider":
        """This provider, configured for one pipeline stage (`config.GROQ_STAGES`)."""
        return self

    def metered(self, sink: Callable[[dict], None],
                invalid: Callable[[dict], None] | None = None) -> "Provider":
        """A copy that reports every call's usage to `sink` and every invalid reply to `invalid`: a copy, so
        questions sharing a provider never mix their costs."""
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
