"""Route every golden question with the classifier alone, twice (NEO, the SEC classifier).

    python -m evaluation.routing            # from server/; Groq's gpt-oss-20b only
    python -m evaluation.routing --passes 3
    python -m evaluation.routing --labelled # the route-labelled set (NEO, R7)

Every golden question is about the filings (the unanswerable ones too: their
right answer is to search and then say the filing does not say), so every one
should route to retrieval. Two passes over the same questions show whether the
routing is repeatable: at temperature 1.0 the old classifier sent 5 questions to
clarify in the 1.8 baseline and 10 in the 2.6 run.

Costs only classifier calls: no retrieval, no answers, no judge. Questions the
rules settle cost nothing. Writes evaluation/results/routing_check.json, which
is not a Results row.

`--labelled` routes the route-labelled set instead (`route_labels.jsonl`, NEO
R7): 30 questions apart from the golden set, each with the route it should
take (retrieval, decompose, direct, calculate, clarify), so 6.3's confusion
matrix has more than one column. A question the classifier sends to retrieval
then has its facets read (one gpt-oss-20b call), and the split route's rule
(`backend.decompose.wanted`, 6.1) decides whether it is split, as in the pipeline.
Writes evaluation/results/route_labels_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

from backend import decompose, facets, router
from backend.intent_classifier import classify
from backend.llm import get_provider
from evaluation import answers, golden
from evaluation import snapshot as snap
from ingestion.filings import source_name
from utils import config, logs

OUT = config.PROJECT_ROOT / "evaluation" / "results" / "routing_check.json"
LABELS = config.PROJECT_ROOT / "evaluation" / "route_labels.jsonl"
LABELLED_OUT = config.PROJECT_ROOT / "evaluation" / "results" / "route_labels_check.json"
ROUTES = ("retrieval", "decompose", "direct", "calculate", "clarify")
EARLIER = {"baseline": "baa8cc655e3d", "2.6 run": "ae0c0d017245"}   # answer sets to compare with


def route_of(case, sources, provider, split: bool = False) -> dict:
    """The route the classifier picks; with `split`, a retrieval question's facets
    are read and the split route's rule applied, as the pipeline does (6.1)."""
    usage = []
    metered = provider.metered(usage.append)
    intent = classify(case.question, has_index=True, sources=sources, provider=metered,
                      history=answers.history_of(case))
    chosen = router.route(intent, has_index=True)
    reason = intent.reason
    if split and config.DECOMPOSE and chosen.name == router.RETRIEVAL:
        read = facets.extract(case.question, provider=metered)
        why = decompose.wanted(intent, read.result)
        if why:
            chosen, reason = router.split(chosen, why), why
    return {"route": chosen.name, "intent": intent.name,
            "method": intent.method, "reason": reason,
            "tokens": sum((u.get("prompt_tokens") or 0) - (u.get("cached_tokens") or 0)
                          + (u.get("completion_tokens") or 0) for u in usage)}


def load_labels(path=LABELS) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if row["route"] not in ROUTES:
            raise ValueError(f"{row['id']}: route {row['route']!r} is not one of {ROUTES}")
    return rows


def expected_today(label: str) -> str:
    """The route a labelled question should take with the routes that exist now."""
    if label == "decompose" and not hasattr(router, "DECOMPOSE"):
        return router.RETRIEVAL
    return label


def confusion(gold: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    """{gold route: {predicted route: count}}, every route a row and a column."""
    names = list(ROUTES)
    matrix = {g: {p: 0 for p in names} for g in names}
    for g, p in zip(gold, predicted):
        matrix[g][p] += 1
    return matrix


class _Asked:
    """A labelled question in the shape `route_of` reads."""

    def __init__(self, question: str):
        self.question, self.history = question, []


def run_labelled(sources, provider, passes: int) -> int:
    from utils.preprocessing import preprocess

    rows = load_labels()
    runs = []
    for _ in range(passes):
        routed = {}
        for row in rows:
            query = preprocess(row["question"])
            if query.is_empty:      # the pipeline answers an empty question before classifying it
                routed[row["id"]] = {"route": router.CLARIFY, "intent": None, "method": "empty",
                                     "reason": "empty question", "tokens": 0}
            else:
                routed[row["id"]] = route_of(_Asked(query.cleaned), sources, provider, split=True)
        runs.append(routed)
    first = runs[0]
    gold = [row["route"] for row in rows]
    today = [expected_today(g) for g in gold]
    got = [first[row["id"]]["route"] for row in rows]
    wrong = [{"id": row["id"], "question": row["question"], "label": row["route"],
              "expected_today": t, "got": first[row["id"]]["route"], "reason": first[row["id"]]["reason"]}
             for row, t in zip(rows, today) if first[row["id"]]["route"] != t]
    report = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "questions": len(rows), "passes": passes,
        "labels": dict(Counter(gold)),
        "correct_today": len(rows) - len(wrong),
        "confusion_today": confusion(today, got),
        "confusion_labels": confusion(gold, got),
        "wrong": wrong,
        "routes_differ_between_passes": sorted(r["id"] for r in rows
                                               if len({p[r["id"]]["route"] for p in runs}) > 1),
        "tokens_per_pass": [sum(r["tokens"] for r in p.values()) for p in runs],
        "per_case": {r["id"]: [p[r["id"]] for p in runs] for r in rows},
    }
    LABELLED_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"right route today: {report['correct_today']} of {len(rows)}")
    print("gold (rows) x routed (columns):")
    print("  " + " ".join(f"{n:>9}" for n in ROUTES))
    for g in ROUTES:
        print(f"  {g:9} " + " ".join(f"{report['confusion_today'][g][p]:>9}" for p in ROUTES))
    for w in wrong:
        print(f"  {w['id']}: {w['label']} -> {w['got']} ({w['reason']})")
    print(f"differ between passes: {report['routes_differ_between_passes'] or 'none'}")
    return 0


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
    parser.add_argument("--labelled", action="store_true", help="route the route-labelled set (NEO, R7)")
    args = parser.parse_args(argv)
    logs.setup()
    config.GROQ_FALLBACK_MODELS = []

    snapshot = snap.load()
    sources = [source_name(f) for f in snapshot["filings"]]
    if args.labelled:
        return run_labelled(sources, get_provider(), args.passes)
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
