"""Is everything set up? Run it from server/ with:

    ../.venv/Scripts/python.exe -m utils.check
    ../.venv/Scripts/python.exe -m utils.check --live     # two real calls: a key can be present and rejected
"""

import sys
import time

from backend.llm import ProviderError, ProviderNotReady, get_provider
from ingestion.edgar import EdgarNotReady, user_agent
from utils import config


def ready(name: str, check, not_ready: type[Exception], detail: str) -> bool:
    """Print whether `check` passes. Never prints a key."""
    try:
        check()
    except not_ready as exc:
        print(f"{name:10} not ready  {str(exc).splitlines()[0]}")
        return False
    print(f"{name:10} READY      {detail}")
    return True


def live_check() -> bool:
    """A classification and a cited answer, asked for as the pipeline asks. True when both are right."""
    from backend import intent_classifier, rag
    from ingestion.chunker import Chunk

    question, provider = "What were total net sales in fiscal 2026?", get_provider()
    excerpt = Chunk("Total net sales | 478,834 | 416,161 | 391,035", "AAPL 10-K FY2026", 1)
    try:
        started = time.monotonic()
        intent = intent_classifier.classify(question, has_index=True, sources=["AAPL 10-K FY2026"], provider=provider)
        print(f"  classified as {intent.name} ({intent.reason}), {time.monotonic() - started:.1f}s")
        started = time.monotonic()
        answer = rag.answer(question, [(excerpt, 1.0)], provider=provider)
    except ProviderError as exc:
        print(f"  FAILED  {exc}")
        return False
    print(f"  {answer.text()[:200]!r}, {time.monotonic() - started:.1f}s")
    return intent.method == "llm" and "478,834" in answer.text() and answer.cited == [1]


def main(argv: list[str]) -> int:
    answers = ready("groq", get_provider().check_ready, ProviderNotReady, config.GROQ_MODEL)
    ready("edgar", user_agent, EdgarNotReady, "SEC_USER_AGENT set")
    if "--live" in argv:
        works = answers and live_check()
        print("Works end to end." if works else "Not usable. See above.")
        return 0 if works else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
