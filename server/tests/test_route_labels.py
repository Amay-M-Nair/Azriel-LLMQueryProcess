"""The route-labelled set beside the golden set (NEO, R7; for ROADMAP 6.3).

Not marked 6.3: the subphase also needs the cost of each wrong route, and a
decompose route (6.1) to route to.
"""

from collections import Counter

from evaluation import routing


def test_every_route_has_questions_and_every_label_is_a_route():
    rows = routing.load_labels()
    counts = Counter(r["route"] for r in rows)
    assert len(rows) >= 30 and set(counts) == set(routing.ROUTES)
    assert min(counts.values()) >= 4
    assert len({r["id"] for r in rows}) == len(rows)


def test_no_labelled_question_is_a_golden_one():
    from evaluation import golden

    asked = {c.question.strip().lower() for c in golden.load(golden.GOLDEN)}
    assert not [r["id"] for r in routing.load_labels() if r["question"].strip().lower() in asked]


def test_decompose_is_expected_now_that_the_route_exists():
    assert routing.expected_today("decompose") == "decompose"    # 6.1 added the route
    assert routing.expected_today("direct") == "direct"


def test_the_confusion_matrix_has_every_route_as_row_and_column():
    m = routing.confusion(["retrieval", "clarify", "clarify"], ["retrieval", "retrieval", "clarify"])
    assert set(m) == set(routing.ROUTES) and all(set(row) == set(routing.ROUTES) for row in m.values())
    assert m["clarify"]["retrieval"] == 1 and m["clarify"]["clarify"] == 1 and m["retrieval"]["retrieval"] == 1
