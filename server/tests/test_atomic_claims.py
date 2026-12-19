"""Atomic claims (ROADMAP 7.1): the answer prompt asks for one fact per claim, and the evaluation counts them."""

from __future__ import annotations

import json

import pytest

from evaluation import claims, figures, golden
from schemas import Claim
from utils import prompts

pytestmark = pytest.mark.roadmap("7.1")


def record(*texts: str, declined: bool = False) -> dict:
    answer = None if declined else {"claims": [{"text": t, "citations": [1]} for t in texts], "declined": False,
                                    "decline_reason": None}
    return {"case_id": "x", "declined": declined, "answer": answer}


@pytest.mark.parametrize("text", [
    "Apple's net sales were $391,035 million in fiscal 2024.",
    "Microsoft's revenue for the fourth quarter of fiscal 2026 was $90,007 million",
    "Apple's Wearables category includes smartwatches and headphones.",
    "In the 10-K for fiscal 2025, filed October 31, 2025, net sales were $5,000 million.",
    "Net sales were $93 billion in fiscal 2026 (93.0 billion).",
    "Apple's fiscal year is a 52- or 53\u2011week period.",
    "Walmart U.S. comparable sales grew in the quarter.",
])
def test_one_fact_with_at_most_one_figure_is_atomic(text):
    assert claims.compound(text) == []


@pytest.mark.parametrize("text, why", [
    ("Net sales were $391,035 million, up 2% from $383,285 million.", ["figures"]),
    ("Pre-provision profit was $86,807 million, a 1% increase.", ["figures"]),
    ("Revenue rose. Margins fell.", ["sentences"]),
])
def test_two_figures_or_two_sentences_make_a_compound_claim(text, why):
    assert claims.compound(text) == why


def test_an_abbreviation_does_not_end_a_sentence():
    assert claims.compound("U.S. net sales rose in the year.") == []
    assert claims.compound("Chevron Corp. reported a gain.") == []


def test_scores_per_answer_and_none_for_a_decline():
    assert claims.scores(record("Net sales were $5 million.", "Net sales were $5 million, up 3%.")) == \
        {"claims": 2.0, "compound_claim_rate": 0.5}
    assert claims.scores(record(declined=True)) == {"claims": None, "compound_claim_rate": None}


def test_the_answer_prompt_asks_for_atomic_claims_that_stand_alone():
    system = prompts.rag_system()
    assert "Every claim is atomic: one fact, and at most one figure" in system
    assert "names its company" in system and "Atomic claims are not more claims" in system
    description = Claim.model_json_schema()["properties"]["text"]["description"]
    assert "atomic" in description and "one figure" in description


def test_no_prompt_carries_a_golden_answers_figure():
    """A prompt's example must not hand the model an answer the evaluation scores (the 7.3 review found two)."""
    text = open(prompts.__file__, encoding="utf-8").read()
    for case in golden.load(golden.GOLDEN):
        for value, places in figures.figures_in(case.answer):
            if value >= 1000:                         # an amount; a short decimal also reads as a section ("5.3")
                written = f"{value:,.{places}f}"
                assert written not in text, f"{case.id}'s figure {written} is in utils/prompts.py"


def test_atomicity_is_on_record_for_the_rewrite_and_fell_from_the_6_1_build():
    """7.1's record: the rewritten build's answers (the Phase 7 rewrite's full run) against the 6.1 build's."""
    path = claims.__file__.replace("claims.py", "results/claim_atomicity.json")
    try:
        runs = json.loads(open(path, encoding="utf-8").read())
    except FileNotFoundError:
        pytest.skip("run  python -m evaluation.verification atomicity --run split_route --save")
    if not {"split_route", "phase7_rewrite"} <= runs.keys():
        pytest.skip("the rewrite's run is not on record yet")
    assert runs["phase7_rewrite"]["compound_claim_rate"] < runs["split_route"]["compound_claim_rate"]
