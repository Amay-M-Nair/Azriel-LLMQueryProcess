"""Multi-query (ROADMAP 5.2): more search queries, fused with RRF.

The row is `evaluation/results/multi_query_retrieval.json`
(`python -m evaluation.expansion multi-query`): recall against Build C's search
alone, on the same queries and filters.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from backend import multi_query
from backend.llm import ProviderError
from backend.providers.base import Provider
from ingestion import pipeline
from ingestion.chunker import Chunk
from schemas import SearchQueries
from utils import config, prompts
from vectorstore import reranker

pytestmark = pytest.mark.roadmap("5.2")
RESULTS = config.PROJECT_ROOT / "evaluation" / "results"


def chunk(n: int, text: str = "") -> Chunk:
    return Chunk(text=text or f"passage {n}", source="s", page=1, chunk_id=f"c{n}", start_word=0, end_word=1)


class Queue(Provider):
    """Replies in turn, and keeps (system, prompt) for each call."""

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


def queries(*q):
    return json.dumps({"queries": list(q)})


# --- RRF across searches ---------------------------------------------------------------

def test_fuse_sums_reciprocal_ranks_and_cuts_to_k(monkeypatch):
    monkeypatch.setattr(config, "RRF_K", 60)
    a, b, c, d = chunk(0), chunk(1), chunk(2), chunk(3)
    fused = pipeline.fuse([[(a, 0.9), (b, 0.8), (c, 0.7)], [(c, 0.6), (d, 0.5), (b, 0.4)]], k=3)
    # c: 1/63 + 1/61; b: 1/62 + 1/63; a: 1/61; d: 1/62
    assert [h[0].chunk_id for h in fused] == ["c2", "c1", "c0"]
    assert dict((h[0].chunk_id, h[1]) for h in fused) == {"c2": 0.7, "c1": 0.8, "c0": 0.9}, \
        "the cosine is the one from the first list the chunk appears in"


def test_a_tie_goes_to_the_questions_own_order():
    a, b = chunk(0), chunk(1)
    fused = pipeline.fuse([[(a, 0.9)], [(b, 0.8)]], k=2)
    assert [h[0].chunk_id for h in fused] == ["c0", "c1"]


class Store:
    """Answers each search from a fixed list per query text, and records what it was asked."""

    def __init__(self, by_query):
        self.by_query, self.asked = by_query, []

    def __len__(self):
        return 10

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append((query, k, filters))
        return self.by_query[query][:k]


class Scorer:
    """Scores a passage by how many times it says "sales"; records the question it was read with."""

    def __init__(self):
        self.pairs = []

    def score(self, questions, passages):
        self.pairs.extend(zip(questions, passages))
        return np.array([[p.count("sales")] for p in passages], dtype=np.float32)


@pytest.fixture
def embed(monkeypatch):
    texts = []

    def fake(batch):
        texts.append(list(batch))
        return np.zeros((len(batch), 4))
    monkeypatch.setattr("ingestion.embedder.embed", fake)
    return texts


def test_retrieve_searches_every_query_in_the_same_filings_and_reranks_against_the_question(embed, monkeypatch):
    scorer = Scorer()
    monkeypatch.setattr(reranker, "model", lambda name: scorer)
    monkeypatch.setattr(config, "RERANKER", "reranker-mxbai")
    monkeypatch.setattr(config, "RERANK_HEADER", False)
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 3)
    found_only_by_rewording = chunk(9, "total net sales sales")
    store = Store({"revenue?": [(chunk(0), 0.9), (chunk(1), 0.8), (chunk(2), 0.7)],
                   "total net sales": [(found_only_by_rewording, 0.6), (chunk(0), 0.5)]})
    hits = pipeline.retrieve(store, "revenue?", k=3, filters="the filings", queries=["total net sales"])
    assert embed == [["revenue?", "total net sales"]], "embedded together, in one call"
    assert [a[0] for a in store.asked] == ["revenue?", "total net sales"]
    assert all(a[1:] == (3, "the filings") for a in store.asked), "each search: the same k and filter"
    assert hits[0][0] is found_only_by_rewording, "the reranker put it first"
    assert {q for q, _ in scorer.pairs} == {"revenue?"}, "the reranker reads the question itself"
    assert len(hits) == 3


def test_retrieve_without_queries_is_one_search(embed, monkeypatch):
    monkeypatch.setattr(config, "RERANKER", None)
    store = Store({"revenue?": [(chunk(0), 0.9), (chunk(1), 0.8)]})
    hits = pipeline.retrieve(store, "revenue?", k=2)
    assert len(store.asked) == 1 and [h[0].chunk_id for h in hits] == ["c0", "c1"]


# --- The reply and the stage -----------------------------------------------------------

def test_search_queries_validate_as_lines(monkeypatch):
    monkeypatch.setattr(config, "MULTI_QUERY_COUNT", 3)
    assert SearchQueries.parse(queries("a", " b ")).queries == ["a", "b"]
    for bad in ([], ["a", "b", "c", "d"], ["a", ""], ["a\nb"], ["x" * 501]):
        with pytest.raises(ValidationError):
            SearchQueries.parse(queries(*bad))


def test_repeats_and_the_question_itself_are_dropped():
    assert multi_query.distinct("Apple revenue 2026?", ['"apple  revenue 2026?"', "Total net sales", "total net sales",
                                                         "Net sales by category"]) == \
        ["Total net sales", "Net sales by category"]


def test_expand_asks_the_cheap_stage_and_keeps_the_new_queries():
    provider = Queue(queries("Apple total net sales fiscal 2026", "Apple fiscal 2026 statements of operations"))
    result = multi_query.expand("What was Apple's revenue in fiscal 2026?", provider=provider)
    assert result.queries == ["Apple total net sales fiscal 2026", "Apple fiscal 2026 statements of operations"]
    assert result.cost_a_call
    system, user = provider.prompts[0]
    assert "You do not answer the question" in system and str(config.MULTI_QUERY_COUNT) in system
    assert user == "Question: What was Apple's revenue in fiscal 2026?"
    assert config.GROQ_STAGES["expand"] == (config.GROQ_CHEAP_MODEL, "low")
    assert config.GROQ_STAGE_TEMPERATURES["expand"] == 0.0


def test_a_failed_call_searches_the_question_alone():
    result = multi_query.expand("q?", provider=Queue(raises=ProviderError("down")))
    assert result.queries == [] and not result.cost_a_call
    assert multi_query.expand("q?", provider=None).queries == []
    assert multi_query.expand("  ", provider=Queue()).reason == "the question is empty"


def test_the_prompt_forbids_figures_and_keeps_company_and_period():
    system = prompts.MULTI_QUERY_SYSTEM
    assert "Never write a figure" in system
    assert "Keep the company and every fiscal period" in system


def test_multi_query_is_off_until_measured_and_in_the_fingerprint_when_on():
    assert config.MULTI_QUERY is False   # a tie (NEO 5.2)
    from pathlib import Path
    source = Path(config.PROJECT_ROOT / "evaluation" / "answers.py").read_text(encoding="utf-8")
    assert 'settings["multi_query"] = config.MULTI_QUERY_COUNT' in source


# --- The pipeline, end to end ----------------------------------------------------------

def test_the_pipeline_searches_the_extra_queries_when_on(monkeypatch):
    from backend.query_processor import process

    monkeypatch.setattr(config, "MULTI_QUERY", True)
    monkeypatch.setattr(config, "RERANKER", None)
    monkeypatch.setattr(config, "FACET_FILTERS", False)
    monkeypatch.setattr(config, "DECLINE_OUTSIDE_INDEX", False)
    monkeypatch.setattr("ingestion.embedder.embed", lambda batch: np.ones((len(batch), 4)))

    class Tiny(Store):
        sources = ["AAPL 10-K FY2026"]
        total_words = 100

    store = Tiny({"What was Apple's revenue?": [(chunk(0, "Revenue was up."), 0.9)],
                  "Apple total net sales": [(chunk(1, "Total net sales were $416 billion."), 0.8)]})
    provider = Queue('{"periods":[],"metric":null}', queries("Apple total net sales"))
    plan = process("What was Apple's revenue?", store=store, provider=provider)
    assert plan.trace.expansion.queries == ["Apple total net sales"]
    assert [a[0] for a in store.asked] == ["What was Apple's revenue?", "Apple total net sales"]
    assert {c.chunk_id for c, _ in plan.sources} == {"c0", "c1"}
    assert "expand" in plan.trace.timings
    assert plan.trace.api_calls == 2 + 1, "facets, expansion, and the answer to come"


# --- The row ---------------------------------------------------------------------------

def test_the_row_compares_recall_at_20_against_build_c():
    path = RESULTS / "multi_query_retrieval.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.expansion multi-query")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert {"recall_at_5", "recall_at_20", "mrr", "ndcg_at_10"} <= set(result["paired"])
    assert result["questions"]["answerable"] == 89
    assert result["answers"] == "5225e2190219", "Build C's queries and filters"
    assert 0 <= result["union_recall"] <= 1 and result["timing"]["model_call"]["n"] >= 0


def test_the_union_row_reranks_every_candidate():
    path = RESULTS / "multi_query_union_retrieval.json"
    if not path.exists():
        pytest.skip("run  python -m evaluation.expansion multi-query")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert "every chunk" in result["reranked"] and result["answers"] == "5225e2190219"
    assert result["timing"]["rerank"]["pairs_p50"] >= config.RERANK_CANDIDATES
