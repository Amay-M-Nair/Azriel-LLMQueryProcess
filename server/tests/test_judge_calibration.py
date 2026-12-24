"""Judge calibration (ROADMAP 7.5): the owner's hand labels against the judge's faithfulness grades."""

from __future__ import annotations

import json

import pytest

from evaluation import calibration as cal

pytestmark = pytest.mark.roadmap("7.5")


def test_the_judge_calls_an_answer_faithful_only_when_nothing_is_unsupported():
    assert cal.judge_label(1.0) == cal.FAITHFUL
    assert cal.judge_label(0.97) == cal.NOT_FAITHFUL and cal.judge_label(0.0) == cal.NOT_FAITHFUL
    assert cal.judge_label(None) is None


def test_kappa_is_reported_with_its_interval_and_unsure_is_left_out():
    scores = {"a": 1.0, "b": 1.0, "c": 0.5, "d": 0.6, "e": 1.0, "f": 1.0}
    result = {"per_case": {i: {"faithfulness": s} for i, s in scores.items()}}
    sample = {"run": "r", "answers": "x", "how": "all", "seed": 1, "cases": list(scores)}
    labelled = {"a": {"label": "faithful"}, "b": {"label": "faithful"}, "c": {"label": "not faithful"},
                "d": {"label": "faithful"}, "e": {"label": "unsure"}, "f": {"label": "faithful"}}
    out = cal.report(result, sample, labelled, partly={"c"})
    assert out["labelled"] == 5 and out["labels"]["unsure"] == 1
    judge = out["judge"]
    assert judge["disagree"] == ["d"] and judge["agreement"] == pytest.approx(0.8)
    assert judge["kappa"]["value"] == pytest.approx(0.545, abs=0.01) and len(judge["kappa"]["ci"]) == 2
    assert out["verdict"]["agreement"] == 1.0


def test_the_report_is_what_the_labels_give():
    sample = json.loads(cal.SAMPLE.read_text(encoding="utf-8"))
    out = json.loads(cal.REPORT.read_text(encoding="utf-8"))
    assert set(cal.labels()) == set(sample["cases"]) and out["labelled"] >= 45
    kappa = out["judge"]["kappa"]
    assert -1 <= kappa["ci"][0] <= kappa["value"] <= kappa["ci"][1] <= 1
