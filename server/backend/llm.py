"""The answer provider, and how a pipeline stage asks it."""

from typing import Callable

from backend.providers.base import InvalidReply, Provider, ProviderError, ProviderNotReady, R
from backend.providers.groq_provider import GroqProvider
from utils import logs

log = logs.get(__name__)

__all__ = ["InvalidReply", "Provider", "ProviderError", "ProviderNotReady", "attempt", "get_provider"]


def get_provider() -> Provider:
    return GroqProvider()


def attempt(ask: Callable[[], R], reply: str, call: str) -> tuple[R | None, str]:
    """(what `ask` returns, ""), or (None, why): a stage that fails never takes the question down.

    "Did not validate" is not "failed": the model answered, so the evaluation counts it and does not ask again."""
    try:
        return ask(), ""
    except InvalidReply as exc:
        log.info("%s did not validate: %s", reply, exc)
        return None, f"{reply} did not validate"
    except (ProviderNotReady, ProviderError) as exc:
        log.info("%s failed: %s", call, logs.redact(exc))
    except Exception:
        log.warning("%s failed", call, exc_info=True)
    return None, f"{call} failed"
