"""Judge calibration (ROADMAP 7.5): the owner's hand labels against the judge's faithfulness grades."""

from __future__ import annotations

import json

import pytest

from evaluation import calibration as cal

pytestmark = pytest.mark.roadmap("7.5")


def run(scores: dict[str, float], partly=()):
    result = {"answers": "x", "per_case": {i: {"faithfulness": s} for i, s in scores.items()}}
    records = {i: {"declined": False, "verdict": {"verdict": "partly unsupported" if i in partly else "supported"}}
               for i in scores}
    return result, records


def test_the_judge_calls_an_answer_faithful_only_when_nothing_is_unsupported():
    assert cal.judge_label(1.0) == cal.FAITHFUL
    assert cal.judge_label(0.97) == cal.NOT_FAITHFUL and cal.judge_label(0.0) == cal.NOT_FAITHFUL
    assert cal.judge_label(None) is None


def test_the_sample_keeps_every_doubted_answer_and_is_the_same_each_time():
    scores = {f"c{i}": 1.0 for i in range(80)} | {"low": 0.5}
    result, records = run(scores, partly={"c3"})
    records["c9"]["declined"] = True
    first = cal.draw(result, records, size=20)
    assert {"low", "c3"} <= set(first["cases"]) and "c9" not in first["cases"] and len(first["cases"]) == 20
    assert first["cases"] == cal.draw(result, records, size=20)["cases"]
    assert first["doubted"] == ["c3", "low"]


def test_kappa_is_reported_with_its_interval_and_unsure_is_left_out():
    scores = {"a": 1.0, "b": 1.0, "c": 0.5, "d": 0.6, "e": 1.0, "f": 1.0}
    result, records = run(scores)
    sample = {"run": "r", "answers": "x", "how": "all", "seed": 1, "cases": list(scores)}
    labelled = {"a": {"label": "faithful"}, "b": {"label": "faithful"}, "c": {"label": "not faithful"},
                "d": {"label": "faithful"}, "e": {"label": "unsure"}, "f": {"label": "faithful"}}
    out = cal.report(result, records, sample, labelled, partly={"c"})
    assert out["labelled"] == 5 and out["labels"]["unsure"] == 1
    judge = out["judge"]
    assert judge["disagree"] == ["d"] and judge["agreement"] == pytest.approx(0.8)
    assert judge["kappa"]["value"] == pytest.approx(0.545, abs=0.01) and len(judge["kappa"]["ci"]) == 2
    assert out["verdict"]["agreement"] == 1.0


def test_a_label_is_written_at_once_in_the_samples_order(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "LABELLED", tmp_path / "labels.jsonl")
    monkeypatch.setattr(cal, "load_sample", lambda: {"cases": ["b", "a"]})
    cal.save_label("a", "faithful", "me")
    cal.save_label("b", "not faithful", "me", "claim 2 has the wrong year")
    cal.save_label("a", "unsure", "me")
    assert [(r["case_id"], r["label"]) for r in cal.labels().values()] == [("b", "not faithful"), ("a", "unsure")]
    with pytest.raises(ValueError):
        cal.save_label("a", "maybe", "me")


def test_kappa_is_on_record_from_about_fifty_hand_labels():
    if not cal.REPORT.exists():
        pytest.skip("label with  streamlit run evaluation/label_app.py, then  python -m evaluation.calibration report")
    out = json.loads(cal.REPORT.read_text(encoding="utf-8"))
    assert out["labelled"] >= 45 and out["run"] == cal.RUN
    kappa = out["judge"]["kappa"]
    assert -1 <= kappa["ci"][0] <= kappa["value"] <= kappa["ci"][1] <= 1
