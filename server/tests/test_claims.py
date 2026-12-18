"""Atomic claims (ROADMAP 7.1): the prompt asks for them, and the evaluation measures them."""

from __future__ import annotations

import json

import pytest

from evaluation import claims
from schemas import Claim
from utils import prompts

pytestmark = pytest.mark.roadmap("7.1")


def record(*texts: str, declined: bool = False) -> dict:
    return {"case_id": "x", "declined": declined,
            "answer": None if declined else {"claims": [{"text": t, "citations": [1]} for t in texts],
                                             "declined": False, "decline_reason": None}}


def test_one_fact_with_one_figure_is_atomic():
    assert claims.compound("Apple's net sales were $391,035 million in fiscal 2024.") == []
    assert claims.compound("Microsoft's revenue for the fourth quarter of fiscal 2026 was $90,007 million") == []
    assert claims.compound("Apple's Wearables category includes smartwatches and headphones.") == []


def test_two_different_figures_make_a_compound_claim():
    assert claims.compound("Net sales were $391,035 million, up 2% from $383,285 million.") == ["figures"]
    assert claims.compound("Pre-provision profit was $86,807 million, a 1% increase.") == ["figures"]


def test_a_figure_written_twice_is_one_figure():
    assert claims.compound("Net sales were $93.0 billion, that is 93.0 billion dollars.") == []
    assert claims.compound("Net sales were $93 billion in fiscal 2026 (93.0 billion).") == []


def test_years_days_and_form_names_are_not_figures():
    assert claims.compound("In the 10-K for fiscal 2025, net sales were $5,000 million.") == []
    assert claims.compound("For the quarter ended October 31, 2025, net sales were $5,000 million.") == []


def test_two_sentences_make_a_compound_claim():
    assert claims.compound("Revenue rose. Margins fell.") == ["sentences"]


def test_an_abbreviation_does_not_end_a_sentence():
    assert claims.sentences("U.S. net sales rose in the year.") == ["U.S. net sales rose in the year."]
    assert claims.sentences("Chevron Corp. reported a gain. Income rose.") == [
        "Chevron Corp. reported a gain.", "Income rose."]
    assert claims.compound("Walmart U.S. comparable sales grew in the quarter.") == []


def test_scores_per_answer():
    r = record("Net sales were $5 million.", "Net sales were $5 million, up 3%.")
    assert claims.scores(r) == {"claims": 2.0, "compound_claim_rate": 0.5}


def test_a_declined_answer_has_no_claim_scores():
    assert claims.scores(record(declined=True)) == {"claims": None, "compound_claim_rate": None}


def test_the_report_counts_claims_and_why():
    records = [record("Net sales were $5 million.", "Net sales were $5 million, up 3%."),
               record("Revenue rose. Margins fell."), record(declined=True)]
    out = claims.report(records)
    assert (out["answers"], out["answered"], out["claims"]) == (3, 2, 3)
    assert (out["compound_claims"], out["compound_by_figures"], out["compound_by_sentences"]) == (2, 1, 1)
    assert out["compound_claim_rate"] == pytest.approx(2 / 3)
    assert out["answers_with_a_compound_claim"] == 2
    assert out["claims_per_answer"] == 1.5


def test_the_answer_prompt_asks_for_atomic_claims_that_stand_alone():
    system = prompts.rag_system()
    assert "atomic" in system and "at most one figure" in system
    assert "names its" in system and "company" in system        # a claim stands alone
    assert "Atomic claims are not extra claims" in system        # and padding is not the way to get them


def test_the_schema_tells_the_model_what_a_claim_is():
    description = Claim.model_json_schema()["properties"]["text"]["description"]
    assert "atomic" in description and "one figure" in description


def test_atomicity_is_reported_before_and_after():
    """7.1's "done when": the compound-claim rate is on record for the 6.1 build and for 7.1's run, and fell."""
    path = claims.RESULTS_DIR / "claim_atomicity.json"
    if not path.exists():
        pytest.skip("run `python -m evaluation.claims --save` for both runs first")
    runs = json.loads(path.read_text(encoding="utf-8"))
    if not {"split_route", "atomic_claims"} <= runs.keys():
        pytest.skip("the 7.1 run is not on record yet")
    before, after = runs["split_route"], runs["atomic_claims"]
    assert after["compound_claim_rate"] < before["compound_claim_rate"]
