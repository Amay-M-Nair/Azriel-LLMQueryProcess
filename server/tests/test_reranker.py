"""The cross-encoder reranker (ROADMAP 5.1): top 20 in, best k out.

The rows are `evaluation/results/reranker_retrieval.json` (fp32) and
`reranker_int8_retrieval.json` (int8): recall against search alone, and the
time the reranker adds to a question.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ingestion import pipeline
from ingestion.chunker import Chunk
from utils import config
from vectorstore import reranker

pytestmark = pytest.mark.roadmap("5.1")
RESULTS = config.PROJECT_ROOT / "evaluation" / "results"


def chunk(n: int, text: str) -> Chunk:
    return Chunk(text=text, source="s", page=1, chunk_id=f"c{n}", start_word=0, end_word=1)


class FakeModel:
    """Scores a passage by how many times it says "revenue"."""

    def __init__(self):
        self.pairs = []

    def score(self, queries, passages):
        self.pairs.extend(zip(queries, passages))
        return np.array([[p.count("revenue")] for p in passages], dtype=np.float32)


@pytest.fixture
def fake(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(reranker, "model", lambda name: model)
    return model


class Store:
    """Returns `k` hits, best by cosine first, and records the k asked for."""

    def __init__(self, hits):
        self.hits, self.asked = hits, []

    def __len__(self):
        return len(self.hits)

    def search(self, query_vector, k, query=None, min_similarity=None, filters=None):
        self.asked.append(k)
        return self.hits[:k]


def test_rerank_orders_by_the_cross_encoder_keeps_the_cosine_and_cuts_to_k(fake):
    hits = [(chunk(0, "costs"), 0.9), (chunk(1, "revenue"), 0.8), (chunk(2, "revenue revenue"), 0.7)]
    out = reranker.rerank("What was revenue?", hits, k=2)
    assert [c.chunk_id for c, _ in out] == ["c2", "c1"]
    assert [s for _, s in out] == [0.7, 0.8]
    assert all(q == "What was revenue?" for q, _ in fake.pairs)


def test_equal_scores_keep_the_search_order(fake):
    hits = [(chunk(n, "same"), 1 - n / 10) for n in range(4)]
    assert [c.chunk_id for c, _ in reranker.rerank("q", hits, k=4)] == ["c0", "c1", "c2", "c3"]


def test_retrieve_searches_the_candidates_and_reranks_to_k(fake, monkeypatch):
    monkeypatch.setattr("ingestion.embedder.embed", lambda texts: np.zeros((len(texts), 4)))
    monkeypatch.setattr(config, "RERANKER", "reranker-int8")
    store = Store([(chunk(n, "revenue" if n == 17 else "other"), 1 - n / 100) for n in range(25)])
    out = pipeline.retrieve(store, "revenue?", k=5)
    assert store.asked == [config.RERANK_CANDIDATES]
    assert [c.chunk_id for c, _ in out][0] == "c17" and len(out) == 5
    assert len(fake.pairs) == config.RERANK_CANDIDATES


def test_retrieve_without_a_reranker_or_with_rerank_off_is_search_alone(fake, monkeypatch):
    monkeypatch.setattr("ingestion.embedder.embed", lambda texts: np.zeros((len(texts), 4)))
    store = Store([(chunk(n, "revenue" if n == 17 else "other"), 1 - n / 100) for n in range(25)])
    monkeypatch.setattr(config, "RERANKER", None)
    assert [c.chunk_id for c, _ in pipeline.retrieve(store, "q", k=5)] == ["c0", "c1", "c2", "c3", "c4"]
    monkeypatch.setattr(config, "RERANKER", "reranker")
    assert [c.chunk_id for c, _ in pipeline.retrieve(store, "q", k=5, rerank=False)][0] == "c0"
    assert store.asked == [5, 5] and not fake.pairs


def test_a_missing_export_says_how_to_make_it(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="onnx_export not-exported"):
        reranker.model("not-exported")


@pytest.mark.parametrize("variant, out", [("rerank", "reranker_retrieval"), ("rerank-int8", "reranker_int8_retrieval")])
def test_the_rows_show_recall_against_the_added_latency(variant, out):
    path = RESULTS / f"{out}.json"
    if not path.exists():
        pytest.skip(f"run  python -m evaluation.retrieval_only {variant} --answers bc85d5976596")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert set(result["paired"]) == {"recall_at_5", "recall_at_10", "mrr", "ndcg_at_10"}
    assert result["questions"]["answerable"] == 89 and not result["drift"], "the same top 5 the answers saw"
    timing = result["reranker"]
    assert timing["pairs"] > 0 and timing["ms_per_pair"] > 0 and timing["p95_seconds"] >= timing["p50_seconds"] > 0


def test_the_comparison_header_names_the_filing_and_the_order_follows_the_scores():
    from evaluation import rerankers

    c = {"text": "Net sales rose.", "ticker": "AAPL", "form": "10-K", "fiscal_year": 2026,
         "fiscal_period": "FY", "section": "MD&A"}
    assert rerankers.header(c) == "AAPL 10-K, fiscal 2026 full year | MD&A\nNet sales rose."
    assert rerankers.header({**c, "fiscal_period": "Q3", "section": ""}).startswith("AAPL 10-K, fiscal 2026 Q3\n")
    chunks = [{"n": 0}, {"n": 1}, {"n": 2}]
    assert [x["n"] for x in rerankers.ranked(chunks, [0.1, 0.9, 0.5])] == [1, 2, 0]
    assert rerankers.ranked(chunks, None) == chunks


def test_the_reranker_reads_each_passage_after_its_filings_header(fake, monkeypatch):
    monkeypatch.setattr(config, "RERANK_HEADER", True)
    c = Chunk(text="Net sales rose.", source="s", page=1, chunk_id="c0", ticker="AAPL", form="10-K",
              fiscal_year=2026, fiscal_period="FY", section="MD&A")
    reranker.rerank("q", [(c, 0.9), (chunk(1, "other"), 0.8)], k=2)
    assert fake.pairs[0][1] == "AAPL 10-K, fiscal 2026 full year | MD&A\nNet sales rose."
    monkeypatch.setattr(config, "RERANK_HEADER", False)
    fake.pairs.clear()
    reranker.rerank("q", [(c, 0.9), (chunk(1, "other"), 0.8)], k=2)
    assert fake.pairs[0][1] == "Net sales rose."


def test_the_build_reranks_the_twenty_it_hands_the_model():
    """The owner's build (2026-12-11): mxbai + header, all 20 to the answer model."""
    assert config.RERANKER == "reranker-mxbai" and config.RERANK_HEADER
    assert config.TOP_K == config.RERANK_CANDIDATES == 20
