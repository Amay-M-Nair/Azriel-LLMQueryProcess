"""The refusal path (ROADMAP 5.4): "The filing does not say", never an answer from memory."""

from __future__ import annotations

import json

import pytest

from backend import rag, refusal
from ingestion.chunker import Chunk
from tests.fakes import FakeProvider
from utils import prompts

pytestmark = pytest.mark.roadmap("5.4")


@pytest.mark.parametrize("reason, expected", [
    ("The filing does not say fiscal 2026 revenue.", "The filing does not say fiscal 2026 revenue."),
    ("The excerpts do not provide Chevron's net income for 2026.",
     "The filing does not say Chevron's net income for 2026."),
    ("The excerpts do not give worldwide STELARA sales.", "The filing does not say worldwide STELARA sales."),
    ("The provided excerpts do not include any information about Q4 revenue.",
     "The filing does not say Q4 revenue."),
    ("Excerpt 3 does not state the share count.", "The filing does not say the share count."),
    ("The filings do not say: the index holds CVX for fiscal 2023-2025.",
     "The filing does not say: the index holds CVX for fiscal 2023-2025."),
    ("Q4 is not reported on its own.", "The filing does not say: Q4 is not reported on its own."),
    (None, None),
])
def test_every_decline_opens_with_the_same_words(reason, expected):
    assert refusal.worded(reason) == expected


def excerpt():
    return [(Chunk(text="Net income was $12,299 million.", source="CVX 10-K FY2025", page=1,
                   chunk_id="c0", start_word=0, end_word=5), 0.9)]


def test_the_answer_stage_rewords_a_decline_and_a_stated_gap():
    declined = json.dumps({"claims": [], "declined": True,
                           "decline_reason": "The excerpts do not give Chevron's 2026 net income."})
    got = rag.answer("What will Chevron's net income be in 2026?", excerpt(), provider=FakeProvider(declined))
    assert got.declined and got.text() == "The filing does not say Chevron's 2026 net income."
    partial = json.dumps({"claims": [{"text": "In fiscal 2025, net income was $12,299 million.", "citations": [1]}],
                          "declined": False, "decline_reason": "The excerpts do not provide 2026 net income."})
    got = rag.answer("What will Chevron's net income be in 2026?", excerpt(), provider=FakeProvider(partial))
    assert got.text().endswith(" The filing does not say 2026 net income.")


def test_the_prompt_asks_for_the_wording_and_offers_no_answer_from_memory():
    system = prompts.RAG_SYSTEM
    assert system.count('beginning "The filing does not say"') == 2
    assert '"The filing does not say fiscal 2026 revenue."' in system
    assert "Beyond your documents" not in system and "own knowledge" in system  # rule 1 forbids it


def test_nothing_found_opens_with_the_same_words():
    assert refusal.NOTHING_FOUND.startswith(refusal.OPENING + ":")

