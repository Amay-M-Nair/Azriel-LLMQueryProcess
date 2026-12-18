"""Router accuracy (ROADMAP 6.3): `python -m evaluation.router_accuracy` writes
`evaluation/results/router_accuracy.json`."""

from __future__ import annotations

import json

import pytest

from backend import router
from evaluation import router_accuracy as ra
from utils import config

pytestmark = pytest.mark.roadmap("6.3")


def test_the_matrix_counts_label_against_route():
    table = ra.matrix(["retrieval", "clarify", "clarify"], ["retrieval", "retrieval", "clarify"])
    assert table["clarify"]["retrieval"] == 1 and table["clarify"]["clarify"] == 1
    assert set(table) == set(ra.ROUTES) and all(set(row) == set(ra.ROUTES) for row in table.values())
    assert ra.accuracy(table)["right"] == 2 and ra.accuracy(table)["of"] == 3


def test_route_costs_take_searched_routes_from_the_full_run():
    full = [{"route": "retrieval", "cost": 0.002, "seconds": 20, "api_calls": 3},
            {"route": "decompose", "cost": 0.004, "seconds": 30, "api_calls": 5}]
    labelled = [{"route": "retrieval", "cost": 9.0, "seconds": 99, "api_calls": 9},
                {"route": "clarify", "cost": 0.0, "seconds": 0.5, "api_calls": 1}]
    costs = ra.route_costs(full, labelled)
    assert costs["retrieval"]["cost"] == 0.002, "a labelled retrieval answer does not stand in for 101 golden ones"
    assert costs["clarify"]["from"] == "labelled answers" and "direct" not in costs


def test_a_wrong_route_is_priced_from_both_routes():
    costs = {"retrieval": {"cost": 0.002, "seconds": 20.0, "calls": 3}, "clarify": {"cost": 0.0, "seconds": 0.5,
                                                                              "calls": 1}}
    table = ra.matrix(["clarify"], ["retrieval"])
    rows = ra.wrong_route_costs(costs, table, {}, {"clarify->retrieval": [{"id": "clar-hello"}]})
    first = rows[0]
    assert (first["label"], first["routed"], first["seen"]) == ("clarify", "retrieval", 1)
    assert first["extra_cost"] == 0.002 and first["extra_seconds"] == 19.5 and first["examples"]
    assert len(rows) == len(ra.ROUTES) * (len(ra.ROUTES) - 1), "every wrong route, seen or not"
    assert all(r["extra_cost"] is None for r in rows if "direct" in (r["label"], r["routed"])), "direct unmeasured"


def test_what_missing_the_split_costs_the_answer():
    now = {"a-q4": {"answer_correctness": 0.9, "figure_recall": 1.0, "faithfulness": 1.0, "multi_hop_pass": 1.0,
                    "declined": False},
           "a-sum": {"answer_correctness": 0.5, "figure_recall": None, "faithfulness": 1.0, "declined": False}}
    before = {"a-q4": {"answer_correctness": 0.3, "figure_recall": 0.0, "faithfulness": 1.0, "multi_hop_pass": 0.0,
                       "declined": True},
              "a-sum": {"answer_correctness": 0.5, "figure_recall": None, "faithfulness": 0.8, "declined": False}}
    measured = ra.consequences(now, before, ["a-q4", "a-sum"])[f"{router.DECOMPOSE}->{router.RETRIEVAL}"]
    assert measured["answer_correctness"]["lost_on_retrieval"] == 0.3
    assert measured["multi_hop_pass"] == {"split": 1.0, "retrieval": 0.0, "of": 1}
    assert measured["declined"] == {"split": 0, "retrieval": 1}


# --- Done when: both are reported --------------------------------------------------------------

def test_the_confusion_matrix_and_the_cost_of_each_wrong_route_are_reported():
    path = config.PROJECT_ROOT / "evaluation" / "results" / "router_accuracy.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.router_accuracy  (from server/)")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["questions"] == 30 and sum(map(sum, (r.values() for r in report["confusion"].values()))) == 30
    assert len(report["wrong_route_costs"]) == len(ra.ROUTES) * (len(ra.ROUTES) - 1)
    for row in report["wrong_route_costs"]:
        assert row["effect"]
        if row["seen"]:
            assert row["extra_cost"] is not None and row["extra_seconds"] is not None, row
