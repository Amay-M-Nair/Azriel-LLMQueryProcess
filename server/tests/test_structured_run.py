"""3.3's *done when*: invalid replies about 0, with no quality drop.

Reads the run written by

    python -m evaluation.evaluate --name "Structured outputs" --out structured_outputs --order 5

(from server/), and compares it, question by question, with the run before
structured outputs (the SEC classifier, `sec_classifier.json`). Until that run
exists these skip, and a skip leaves 3.3 unticked.

answer_relevancy and answer_correctness are compared where retrieval found the
evidence, by the owner's acceptance of D7 (NEO): see `D7_METRICS`.
"""

import json

import pytest

from evaluation import evaluate, judge, metrics

pytestmark = pytest.mark.roadmap("3.3")

RESULT = evaluate.RESULTS_DIR / "structured_outputs.json"
BEFORE = evaluate.RESULTS_DIR / "sec_classifier.json"

#: "About 0", as a number: at most 1 in 100 structured calls invalid, and no
#: question left without a usable reply after its retry.
MAX_INVALID_RATE = 0.01
MAX_UNRECOVERED = 0

#: What "no quality drop" is checked on: every RAGAS metric, and recall@5 (the
#: excerpts the answer model saw, which the classifier and rewriter decide).
QUALITY = ("recall_at_5", *judge.METRICS)

#: The metrics D7 moves (NEO, accepted by the owner on 2026-12-03). On a question
#: whose evidence retrieval missed, the SEC classifier's answer had an uncited
#: "Beyond your documents" section the judge gave partial credit, and 3.3's
#: answer gives the closest cited information or declines. So these two are
#: compared on the questions where retrieval found the evidence (recall@5 > 0),
#: where the answer itself is what changed. Phase 4 grows that set.
D7_METRICS = ("answer_relevancy", "answer_correctness")


def load(path):
    if not path.exists():
        pytest.skip(f"no {path.name} yet: run  python -m evaluation.evaluate --name \"Structured outputs\" "
                    "--out structured_outputs --order 5  (from server/)")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_run_is_comparable():
    now, before = load(RESULT), load(BEFORE)
    assert now["snapshot"] == before["snapshot"]
    assert now["questions"] == before["questions"], "a different or partly graded set"
    assert now["questions"]["judged"] == now["questions"]["answerable"]


def test_invalid_replies_are_about_zero():
    structured = load(RESULT)["structured"]
    assert structured["calls"] > 0, "no structured calls were metered"
    assert structured["invalid_rate"] <= MAX_INVALID_RATE, structured
    assert structured["unrecovered"] <= MAX_UNRECOVERED, structured


@pytest.mark.parametrize("metric", QUALITY)
def test_no_quality_drop(metric):
    """Worse only counts when resampling the questions cannot explain it:
    the paired interval of (now - before) lying wholly below 0. The D7 metrics
    are read where retrieval found the evidence."""
    now, before = load(RESULT)["per_case"], load(BEFORE)["per_case"]
    cases = [c for c in now if metric not in D7_METRICS or (now[c].get("recall_at_5") or 0) > 0]
    pairs = [(before[c][metric], now[c][metric]) for c in cases
             if c in before and before[c].get(metric) is not None and now[c].get(metric) is not None]
    assert pairs, f"no question has {metric} in both runs"
    a, b = zip(*pairs)
    difference, low, high = metrics.paired_difference(a, b)
    assert high >= 0, f"{metric} dropped by {-difference:.3f} [{low:.3f}, {high:.3f}]"
