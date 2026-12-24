"""Router accuracy (ROADMAP 6.3): the route-labelled questions, and routing them as the pipeline does."""

from __future__ import annotations

from collections import Counter

import pytest

from evaluation import golden
from evaluation import router_accuracy as ra
from tests.fakes import NO_FACETS, FakeProvider, facets_reply
from utils import config

pytestmark = pytest.mark.roadmap("6.3")
SOURCES = ["AAPL 10-K FY2026"]


def test_every_route_has_questions_and_none_is_a_golden_one():
    rows = ra.load_labels()
    counts = Counter(r["route"] for r in rows)
    assert len(rows) >= 30 and set(counts) == set(ra.ROUTES) and min(counts.values()) >= 4
    assert len({r["id"] for r in rows}) == len(rows)
    asked = {c.question.strip().lower() for c in golden.load(golden.GOLDEN)}
    assert not [r["id"] for r in rows if r["question"].strip().lower() in asked]


@pytest.mark.parametrize("question, replies, route", [
    ("   ", [], "clarify"), ("2 + 2", [], "calculate"),
    ("What were Apple's net sales in fiscal 2026?", [facets_reply(("AAPL", 2026, "FY"))], "retrieval"),
    ("What were Apple's net sales in Q4 2026?", [facets_reply(("AAPL", 2026, "Q4"))], "decompose"),
    ("explain transformers", ['{"intent": "general", "requires_retrieval": false}', NO_FACETS], "direct"),
])
def test_a_question_takes_the_route_the_pipeline_gives_it(question, replies, route):
    assert ra.route_of(question, SOURCES, FakeProvider(*replies))[0] == route


def test_the_matrix_counts_label_against_route():
    table = ra.confusion(["retrieval", "clarify", "clarify"], ["retrieval", "retrieval", "clarify"])
    assert set(table) == set(ra.ROUTES) and all(set(row) == set(ra.ROUTES) for row in table.values())
    assert table["clarify"] == {"retrieval": 1, "decompose": 0, "direct": 0, "calculate": 0, "clarify": 1}
    assert ra.LABELS.parent == config.PROJECT_ROOT / "evaluation"
