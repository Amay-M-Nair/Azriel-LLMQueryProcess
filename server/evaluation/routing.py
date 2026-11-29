"""Route every golden question with the classifier alone, twice (NEO, the SEC classifier).

    python -m evaluation.routing            # from server/; Groq's gpt-oss-20b only
    python -m evaluation.routing --passes 3

Every golden question is about the filings (the unanswerable ones too: their
right answer is to search and then say the filing does not say), so every one
should route to retrieval. Two passes over the same questions show whether the
routing is repeatable: at temperature 1.0 the old classifier sent 5 questions to
clarify in the 1.8 baseline and 10 in the 2.6 run.

Costs only classifier calls: no retrieval, no answers, no judge. Questions the
rules settle cost nothing. Writes evaluation/results/routing_check.json, which
is not a Results row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

from backend import router
from backend.intent_classifier import classify
from backend.llm import get_provider
from evaluation import answers, golden
from evaluation import snapshot as snap
from ingestion.filings import source_name
from utils import config, logs

OUT = config.PROJECT_ROOT / "evaluation" / "results" / "routing_check.json"
EARLIER = {"baseline": "baa8cc655e3d", "2.6 run": "ae0c0d017245"}   # answer sets to compare with


def route_of(case, sources, provider) -> dict:
    usage = []
    metered = provider.metered(usage.append)
    intent = classify(case.question, has_index=True, sources=sources, provider=metered,
                      history=answers.history_of(case))
    return {"route": router.route(intent, has_index=True).name, "intent": intent.name,
            "method": intent.method, "reason": intent.reason,
            "tokens": sum((u.get("prompt_tokens") or 0) - (u.get("cached_tokens") or 0)
                          + (u.get("completion_tokens") or 0) for u in usage)}


def earlier_routes(cases) -> dict[str, dict[str, str]]:
    out = {}
    for label, answer_set in EARLIER.items():
        folder = config.ANSWER_CACHE_DIR / answer_set
        if folder.exists():
            out[label] = {c.id: json.loads((folder / f"{c.id}.json").read_text(encoding="utf-8"))["route"]
                          for c in cases if (folder / f"{c.id}.json").exists()}
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args(argv)
    logs.setup()
    config.GROQ_FALLBACK_MODELS = []

    snapshot = snap.load()
    sources = [source_name(f) for f in snapshot["filings"]]
    cases = golden.load(golden.GOLDEN)
    provider = get_provider()
    passes = []
    for n in range(1, args.passes + 1):
        started, routed = time.monotonic(), {}
        for case in cases:
            routed[case.id] = route_of(case, sources, provider)
        passes.append(routed)
        counts = Counter(r["route"] for r in routed.values())
        print(f"pass {n}: {dict(counts)}, by method {dict(Counter(r['method'] for r in routed.values()))}, "
              f"{sum(r['tokens'] for r in routed.values())} tokens, {time.monotonic() - started:.0f}s", flush=True)

    first = passes[0]
    disagree = sorted(c.id for c in cases if len({p[c.id]["route"] for p in passes}) > 1)
    missed = sorted(c.id for c in cases if any(p[c.id]["route"] != router.RETRIEVAL for p in passes))
    before = earlier_routes(cases)
    report = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "cases": len(cases), "passes": args.passes,
        "retrieval_every_pass": sum(1 for c in cases if all(p[c.id]["route"] == router.RETRIEVAL for p in passes)),
        "routes_differ_between_passes": disagree,
        "not_retrieval": {cid: [p[cid]["route"] + " (" + p[cid]["reason"] + ")" for p in passes] for cid in missed},
        "by_method": dict(Counter(r["method"] for r in first.values())),
        "tokens_per_pass": [sum(r["tokens"] for r in p.values()) for p in passes],
        "earlier": {label: {"retrieval": sum(1 for r in routes.values() if r == router.RETRIEVAL),
                            "routes": dict(Counter(routes.values()))} for label, routes in before.items()},
        "per_case": {c.id: [p[c.id] for p in passes] for c in cases},
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nretrieval on every pass: {report['retrieval_every_pass']} of {len(cases)}")
    for label, e in report["earlier"].items():
        print(f"  {label}: retrieval {e['retrieval']} of {len(cases)} {e['routes']}")
    print(f"routes that differ between passes: {disagree or 'none'}")
    for cid, why in report["not_retrieval"].items():
        print(f"  {cid}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
