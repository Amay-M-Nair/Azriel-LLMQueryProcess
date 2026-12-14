"""HyDE (ROADMAP 5.3): search with a hypothetical answering passage.

The rows are `evaluation/results/hyde_retrieval.json` (HyDE alone) and
`hyde_union_retrieval.json` (HyDE beside the question, the reranker over every
candidate): `python -m evaluation.expansion hyde`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from backend import hyde
from backend.llm import ProviderError
from backend.providers.base import Provider
from ingestion import pipeline
from ingestion.chunker import Chunk
from schemas import HypotheticalPassage
from utils import config, prompts
from vectorstore import reranker

pytestmark = pytest.mark.roadmap("5.3")
RESULTS = config.PROJECT_ROOT / "evaluation" / "results"


def chunk(n: int, text: str = "") -> Chunk:
    return Chunk(text=text or f"passage {n}", source="s", page=1, chunk_id=f"c{n}", start_word=0, end_word=1)


class Queue(Provider):
    name = "fake"

    def __init__(self, *replies, raises=None):
        self.replies, self.raises, self.prompts = list(replies), raises, []

    def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        if self.raises:
            raise self.raises
        yield self.replies.pop(0)

    def check_ready(self):
        return None


class Store:
    """Answers each search from a fixed list per keyword text; records (keyword text, vector)."""

    def __init__(self, by_query):
        self.by_query, self.asked = by_query, []

    def __len__(self):
        return 10

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append((query, tuple(np.asarray(query_vector).tolist())))
        return self.by_query[(query, float(query_vector[0]))][:k]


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
    provider = Queue(json.dumps({"passage": "Total net sales increased 6% to $416.2 billion in fiscal 2026."}))
    result = hyde.write("What was Apple's revenue growth in fiscal 2026?", provider=provider)
    assert result.passage == "Total net sales increased X% to $X billion in fiscal 2026."
    assert result.cost_a_call
    assert provider.prompts[0][1] == "Question: What was Apple's revenue growth in fiscal 2026?"
    assert config.GROQ_STAGES["hyde"] == (config.GROQ_CHEAP_MODEL, "low")
    assert config.GROQ_STAGE_TEMPERATURES["hyde"] == 0.0


def test_a_failed_call_searches_the_question_alone():
    result = hyde.write("q?", provider=Queue(raises=ProviderError("down")))
    assert result.passage is None and not result.cost_a_call
    assert hyde.write("q?", provider=None).passage is None


# --- The search ------------------------------------------------------------------------

@pytest.fixture
def embed(monkeypatch):
    """The first coordinate of each vector says which text it came from: 1.0 the question, 2.0 the passage."""
    def fake(batch):
        return np.array([[1.0 if i == 0 else 2.0, 0, 0, 0] for i in range(len(batch))])
    monkeypatch.setattr("ingestion.embedder.embed", fake)


class Scorer:
    def __init__(self):
        self.questions = set()

    def score(self, questions, passages):
        self.questions.update(questions)
        return np.array([[p.count("sales")] for p in passages], dtype=np.float32)


def test_the_passage_is_searched_by_meaning_with_the_questions_words(embed, monkeypatch):
    scorer = Scorer()
    monkeypatch.setattr(reranker, "model", lambda name: scorer)
    monkeypatch.setattr(config, "RERANKER", "reranker-mxbai")
    monkeypatch.setattr(config, "RERANK_HEADER", False)
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 2)
    store = Store({("revenue?", 1.0): [(chunk(0), 0.9), (chunk(1), 0.8)],
                   ("revenue?", 2.0): [(chunk(2, "net sales sales"), 0.7), (chunk(0), 0.6)]})
    hits = pipeline.retrieve(store, "revenue?", k=2, passage="Total net sales were $X billion.")
    assert [q for q, _ in store.asked] == ["revenue?", "revenue?"], "both keyword halves read the question"
    assert [v[0] for _, v in store.asked] == [1.0, 2.0], "the second search is the passage's vector"
    assert hits[0][0].chunk_id == "c2" and scorer.questions == {"revenue?"}


def test_the_union_pool_lets_the_reranker_read_every_candidate(embed, monkeypatch):
    monkeypatch.setattr(reranker, "model", lambda name: Scorer())
    monkeypatch.setattr(config, "RERANKER", "reranker-mxbai")
    monkeypatch.setattr(config, "RERANK_HEADER", False)
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 2)
    lists = {("revenue?", 1.0): [(chunk(0), 0.9), (chunk(1), 0.8)],
             ("revenue?", 2.0): [(chunk(2), 0.7), (chunk(3, "sales"), 0.6)]}
    # c3 is last in RRF order, so the RRF top 2 never reaches the reranker; the union does.
    monkeypatch.setattr(config, "EXPANSION_POOL", "rrf")
    assert "c3" not in {c.chunk_id for c, _ in pipeline.retrieve(Store(lists), "revenue?", k=2, passage="p")}
    monkeypatch.setattr(config, "EXPANSION_POOL", "union")
    assert pipeline.retrieve(Store(lists), "revenue?", k=2, passage="p")[0][0].chunk_id == "c3"


@pytest.mark.hyde_on
def test_the_build_searches_with_hyde_beside_the_question():
    """The owner's yes (2026-12-15): HyDE + question, the reranker over every candidate."""
    assert config.HYDE is True and config.EXPANSION_POOL == "union" and config.MULTI_QUERY is False


@pytest.mark.hyde_on
def test_the_pipeline_searches_with_the_passage_beside_the_question(monkeypatch):
    from backend.query_processor import answer_now, process

    monkeypatch.setattr(config, "RERANKER", None)
    monkeypatch.setattr(config, "FACET_FILTERS", False)
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.array(
        [[1.0 if i == 0 else 2.0, 0, 0, 0] for i in range(len(batch))]))

    class Tiny(Store):
        sources = ["AAPL 10-K FY2026"]
        total_words = 100

    question = "What was Apple's revenue?"
    store = Tiny({(question, 1.0): [(chunk(0, "Revenue was up."), 0.9)],
                  (question, 2.0): [(chunk(1, "Total net sales were $416 billion."), 0.8)]})
    answer = json.dumps({"claims": [{"text": "Total net sales were $416 billion.", "citations": [1]}],
                         "declined": False, "decline_reason": None})
    provider = Queue('{"periods":[],"metric":null}', json.dumps({"passage": "Total net sales were $416.2 billion."}),
                     answer)
    plan = process(question, store=store, provider=provider)
    assert plan.trace.hypothetical.passage == "Total net sales were $X billion."
    assert [v[0] for _, v in store.asked] == [1.0, 2.0], "the question's search, then the passage's"
    assert {c.chunk_id for c, _ in plan.sources} == {"c0", "c1"}
    assert "hyde" in plan.trace.timings and plan.trace.api_calls == 3, "facets, HyDE, the answer"
    assert answer_now(plan).startswith("Total net sales")


# --- The rows --------------------------------------------------------------------------

@pytest.mark.parametrize("out", ["hyde_retrieval", "hyde_union_retrieval"])
def test_the_rows_compare_recall_at_20_against_build_c(out):
    path = RESULTS / f"{out}.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.expansion hyde")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert {"recall_at_5", "recall_at_20", "mrr"} <= set(result["paired"])
    assert result["questions"]["answerable"] == 89 and result["answers"] == "5225e2190219"


def test_the_evaluations_second_search_uses_the_answers_own_passage(monkeypatch):
    """recall@10, MRR and recall@20 come from a second search: it must be the answer's own."""
    from evaluation import evaluate

    seen = {}

    def fake_retrieve(store, query, k=None, filters=None, queries=(), passage=None):
        seen.update(query=query, k=k, queries=tuple(queries), passage=passage)
        return []
    monkeypatch.setattr(evaluate, "retrieve", fake_retrieve)
    record = {"route": "retrieval", "contexts": [{}], "filter": None, "search_query": "q",
              "search_queries": None, "hypothetical": "Total net sales were $X."}
    evaluate.deep_contexts(store=None, record=record, k=20)
    assert seen == {"query": "q", "k": 20, "queries": (), "passage": "Total net sales were $X."}
