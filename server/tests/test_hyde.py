"""HyDE (ROADMAP 5.3): search with a hypothetical answering passage."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from backend import hyde
from backend.llm import ProviderError
from backend.query_processor import answer_now, process
from ingestion import pipeline
from ingestion.chunker import Chunk
from schemas import HypotheticalPassage
from tests.fakes import NO_FACETS, FakeProvider, answer_reply
from utils import config, prompts

pytestmark = pytest.mark.roadmap("5.3")


def chunk(n: int, text: str = "") -> Chunk:
    return Chunk(text=text or f"passage {n}", source="s", page=1, chunk_id=f"c{n}")


class Store:
    """Answers each search from a fixed list per vector; records (keyword text, first coordinate)."""

    narrowed, sources = False, ["AAPL 10-K FY2026"]

    def __init__(self, by_vector):
        self.by_vector, self.asked = by_vector, []

    def __len__(self):
        return 10

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append((query, float(query_vector[0])))
        return self.by_vector[float(query_vector[0])][:k]


# --- No made-up figures ----------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Total net sales were $416.2 billion in fiscal 2026.", "Total net sales were $X billion in fiscal 2026."),
    ("an increase of 6% compared to 2025", "an increase of X% compared to 2025"),
    ("approximately 166,000 full-time employees", "approximately X full-time employees"),
    ("repurchased 53.4 million shares during the third quarter of 2026",
     "repurchased X million shares during the third quarter of 2026"),
    ("$X million in fiscal 2024 and 2025", "$X million in fiscal 2024 and 2025"),
    ("its Q3 10-K and Form 10-Q for fiscal 2026", "its Q3 10-K and Form 10-Q for fiscal 2026"),
    ("sales of $1,234.5 million, or 12.5%.", "sales of $X million, or X%."),
])
def test_scrub_keeps_years_and_replaces_every_figure(text, expected):
    assert hyde.scrub(text) == expected


def test_the_prompt_asks_for_placeholders_and_a_filings_wording():
    assert "Never write a figure" in prompts.HYDE_SYSTEM and "as X" in prompts.HYDE_SYSTEM
    assert "You do not answer the question yourself" in prompts.HYDE_SYSTEM


# --- The reply and the stage -----------------------------------------------------------

def test_the_passage_validates_as_one_bounded_text():
    assert HypotheticalPassage.parse('{"passage": " Net sales rose. "}').passage == "Net sales rose."
    for bad in ('{"passage": ""}', json.dumps({"passage": "x" * 1501}), '{"passage": 3}'):
        with pytest.raises(ValidationError):
            HypotheticalPassage.parse(bad)


def test_write_asks_the_cheap_stage_and_scrubs_the_passage():
    provider = FakeProvider(json.dumps({"passage": "Total net sales increased 6% to $416.2 billion in fiscal 2026."}))
    result = hyde.write("What was Apple's revenue growth in fiscal 2026?", provider=provider)
    assert result.passage == "Total net sales increased X% to $X billion in fiscal 2026."
    assert result.cost_a_call
    assert provider.prompts[0][1] == "Question: What was Apple's revenue growth in fiscal 2026?"
    assert config.GROQ_STAGES["hyde"] == (config.GROQ_CHEAP_MODEL, "low")
    assert config.GROQ_STAGE_TEMPERATURES["hyde"] == 0.0


def test_a_failed_call_searches_the_question_alone():
    result = hyde.write("q?", provider=FakeProvider(raises=ProviderError("down")))
    assert result.passage is None and not result.cost_a_call
    assert hyde.write("q?", provider=None).passage is None


# --- The search ------------------------------------------------------------------------

@pytest.fixture
def embed(monkeypatch):
    """The first coordinate of each vector says which text it came from: 1.0 the question, 2.0 the passage."""
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.array(
        [[1.0 if i == 0 else 2.0, 0, 0] for i in range(len(batch))]))


def test_the_passage_is_searched_by_meaning_with_the_questions_words_and_takes_turns(embed):
    store = Store({1.0: [(chunk(0), 0.9), (chunk(1), 0.8)], 2.0: [(chunk(2), 0.7), (chunk(0), 0.6)]})
    hits = pipeline.retrieve(store, "revenue?", 3, passage="Total net sales were $X billion.")
    assert store.asked == [("revenue?", 1.0), ("revenue?", 2.0)], "both keyword halves read the question"
    assert [c.chunk_id for c, _ in hits] == ["c0", "c2", "c1"], "each list's best first, each chunk once"


@pytest.mark.hyde_on
def test_the_pipeline_searches_with_the_passage_beside_the_question(embed):
    store = Store({1.0: [(chunk(0, "Revenue was up."), 0.9)],
                   2.0: [(chunk(1, "Total net sales were $416 billion."), 0.8)]})
    provider = FakeProvider(NO_FACETS, json.dumps({"passage": "Total net sales were $416.2 billion."}),
                            answer_reply("Total net sales were $416 billion.", 1))
    plan = process("What was Apple's revenue?", store=store, provider=provider)
    assert plan.trace.hypothetical.passage == "Total net sales were $X billion."
    assert [v for _, v in store.asked] == [1.0, 2.0], "the question's search, then the passage's"
    assert {c.chunk_id for c, _ in plan.sources} == {"c0", "c1"}
    answer_now(plan)
    assert provider.stages == ["facets", "hyde", "answer"] and "hyde" in plan.trace.timings

