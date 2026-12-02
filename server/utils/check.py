"""Setup checker.  Run it from server/ with:

    ../.venv/Scripts/python.exe -m utils.check
    ../.venv/Scripts/python.exe -m utils.check --live

`--live` is the one that tells you whether the thing actually works. Without
it this only reports whether a key is present, which is a different question:
a key can be present and expired, rejected, out of quota, or pointed at a
model that has been retired. Those all look READY here and fail on the first
real question.

It spends two API calls (more if a reply has to be asked again): one
classification, one short cited answer.
"""

import sys
import time

from backend.llm import PROVIDERS, ProviderError, ProviderNotReady, get_provider, model_for
from utils import config, prompts


def report_readiness() -> list[str]:
    """Print which providers are configured. Returns the ready ones."""
    print(f"Configured provider: {config.PROVIDER}\n")
    ready = []

    for name in PROVIDERS:
        provider = get_provider(name)
        marker = "->" if name == config.PROVIDER else "  "
        try:
            provider.check_ready()
            print(f"{marker} {name:10} READY      {model_for(name)}")
            ready.append(name)
        except ProviderNotReady as exc:
            first_line = str(exc).splitlines()[0]
            print(f"{marker} {name:10} not ready  {first_line}")

    return ready


def live_check(name: str) -> bool:
    """Make real calls and report what came back. True if both worked.

    Both replies are structured (ROADMAP 3.3), asked for and validated the way
    the pipeline asks for them, so what works here works there.
    """
    from backend import rag
    from backend.llm import InvalidReply
    from ingestion.chunker import Chunk
    from schemas import IntentResult

    provider = get_provider(name)
    print(f"\nLive check: {name} ({model_for(name)})")
    print("-" * 60)

    # 1. Classification.
    question = "What were Apple's total net sales in fiscal 2026?"
    system, user = prompts.intent_prompt(question, ["AAPL 10-K FY2026"])
    print(f"  classify {question!r}")
    try:
        started = time.monotonic()
        intent = provider.for_stage("classify").complete_validated(system, user, IntentResult)
        elapsed = time.monotonic() - started
    except InvalidReply as exc:
        print(f"    UNUSABLE  {exc}")
        print("    Routing still works (it falls back), but every ambiguous")
        print("    question will pay for this call and learn nothing.")
        return False
    except (ProviderNotReady, ProviderError) as exc:
        print(f"    FAILED  {exc}")
        return False
    print(f"    {elapsed:.1f}s: intent={intent.intent} requires_retrieval={intent.requires_retrieval}")

    # 2. A cited answer from one excerpt, the contract the retrieval path depends on.
    print("\n  answer from one excerpt")
    excerpt = Chunk("Total net sales | 478,834 | 416,161 | 391,035", "AAPL 10-K FY2026", 1,
                    "check_chunk0", 0, 8)
    try:
        started = time.monotonic()
        answer = rag.answer("What were Apple's total net sales in fiscal 2026?", [(excerpt, 1.0)],
                            provider=provider)
        elapsed = time.monotonic() - started
    except InvalidReply as exc:
        print(f"    UNUSABLE  {exc}")
        return False
    except (ProviderNotReady, ProviderError) as exc:
        print(f"    FAILED  {exc}")
        return False

    print(f"    {elapsed:.1f}s: {answer.text()[:200]!r}")
    correct = "478,834" in answer.text()
    print(f"    states 478,834: {'yes' if correct else 'NO'}")
    print(f"    cites the excerpt: {'yes' if answer.cited == [1] else 'NO'}")
    return correct and answer.cited == [1] and not answer.declined


def report_edgar() -> bool:
    """Whether filings can be fetched. Prints the line; never prints the value."""
    from ingestion.edgar import EdgarNotReady, user_agent

    try:
        user_agent()
    except EdgarNotReady as exc:
        print(f"\n   {'edgar':10} not ready  {str(exc).splitlines()[0]}")
        return False
    print(f"\n   {'edgar':10} READY      SEC_USER_AGENT set")
    return True


def main(argv: list[str]) -> int:
    ready = report_readiness()
    report_edgar()

    if "--live" in argv:
        if not ready:
            print("\nNothing to call. Set up a provider first - see the README.")
            return 1

        target = config.PROVIDER if config.PROVIDER in ready else ready[0]
        if target != config.PROVIDER:
            print(f"\n{config.PROVIDER} is not ready; testing {target} instead.")

        if not live_check(target):
            print("\nThe provider answered, but not usably. See above.")
            return 1
        print("\nWorks end to end.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
