"""Router accuracy (ROADMAP 6.3): the route-labelled questions, routed as the pipeline routes them.

    python -m evaluation.router_accuracy       # from server/; prints the confusion matrix and every wrong route
"""

from __future__ import annotations

import json
import sys

from backend import decompose, facets, router
from backend.intent_classifier import classify
from backend.llm import get_provider
from evaluation import snapshot as snap
from ingestion.filings import source_name
from utils import config, logs
from utils.preprocessing import preprocess

LABELS = config.PROJECT_ROOT / "evaluation" / "route_labels.jsonl"
ROUTES = (router.RETRIEVAL, router.DECOMPOSE, router.DIRECT, router.CALCULATE, router.CLARIFY)


def load_labels() -> list[dict]:
    return [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]


def route_of(question: str, sources: list[str], provider) -> tuple[str, str]:
    """(route, why): the classifier, then the split route's rule on a filing question's facets."""
    query = preprocess(question)
    if query.is_empty:
        return router.CLARIFY, "empty question"
    intent = classify(query.cleaned, has_index=True, sources=sources, provider=provider)
    chosen = router.route(intent, has_index=True)
    if chosen.name == router.RETRIEVAL:
        why = decompose.wanted(intent, facets.extract(query.cleaned, provider=provider).result)
        if why:
            return router.DECOMPOSE, why
    return chosen.name, intent.reason


def confusion(gold: list[str], routed: list[str]) -> dict[str, dict[str, int]]:
    """{gold route: {routed: count}}, every route a row and a column."""
    matrix = {g: dict.fromkeys(ROUTES, 0) for g in ROUTES}
    for g, r in zip(gold, routed):
        matrix[g][r] += 1
    return matrix


def main() -> int:
    logs.setup()
    rows, provider = load_labels(), get_provider()
    sources = [source_name(f) for f in snap.load()["filings"]]
    routed = [route_of(row["question"], sources, provider) for row in rows]
    table = confusion([row["route"] for row in rows], [route for route, _why in routed])
    print(f"right route: {sum(table[r][r] for r in ROUTES)} of {len(rows)}\nlabel (rows) x routed (columns):")
    print("  " + " " * 10 + " ".join(f"{n:>9}" for n in ROUTES))
    for g in ROUTES:
        print(f"  {g:10}" + " ".join(f"{table[g][r]:>9}" for r in ROUTES))
    for row, (route, why) in zip(rows, routed):
        if route != row["route"]:
            print(f"  {row['id']}: {row['route']} -> {route} ({why})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
