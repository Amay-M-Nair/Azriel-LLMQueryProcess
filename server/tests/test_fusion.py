"""RRF fusion in place of the weighted blend (ROADMAP 4.5).

Done when: the hybrid row is filled. The fusion itself is checked here on
hand-worked pools; the rows are `evaluation/results/hybrid_rrf_retrieval.json`
(`python -m evaluation.retrieval_only rrf`, free) and `hybrid_rrf.json`, the
full run with answers and the judge. The last check skips, keeping 4.5
unticked, until that run exists.
"""

import json

import numpy as np
import pytest

from db.store import FUSIONS, PgVectorStore, blend, rrf
from evaluation import answers
from ingestion import pipeline
from utils import config

pytestmark = pytest.mark.roadmap("4.5")

RESULTS = config.PROJECT_ROOT / "evaluation" / "results"


def pool(cosine, raw, ids=None):
    """A candidate pool as the store hands it over: best first by meaning."""
    ids = np.arange(10, 10 * (len(cosine) + 1), 10) if ids is None else np.array(ids)
    return np.array(cosine, dtype="float32"), ids.astype("int64"), np.array(raw, dtype="float32")


def test_rrf_by_hand():
    # Meaning ranks 10, 20, 30; keywords rank 20, then 30; 10 has no keyword match.
    cosine, ids, lexical, fused = rrf(*pool([0.9, 0.8, 0.7], [0.0, 2.0, 1.0]))
    # 20: 1/62 + 1/61 = 0.032522   30: 1/63 + 1/62 = 0.032002   10: 1/61 = 0.016393
    assert ids.tolist() == [20, 30, 10]
    assert np.allclose(fused, [1 / 62 + 1 / 61, 1 / 63 + 1 / 62, 1 / 61])
    assert cosine.tolist() == pytest.approx([0.8, 0.7, 0.9]), "the score returned stays the cosine"
    assert lexical.tolist() == pytest.approx([1.0, 0.5, 0.0]), "the keyword rescue reads the same scale as before"


def test_rrf_uses_only_the_order_of_each_list():
    """Where the blend weighs the size of the gaps, RRF sees only ranks: any
    order-keeping change to either signal changes nothing."""
    cosine, raw = [0.61, 0.60, 0.20, 0.19], [1.0, 3.0, 9.0, 2.0]
    _, ids, _, _ = rrf(*pool(cosine, raw))
    _, squeezed, _, _ = rrf(*pool([0.9, 0.5, 0.4, 0.1], np.array(raw) ** 3))
    assert ids.tolist() == squeezed.tolist()


def test_rrf_and_the_blend_can_disagree():
    # 40 is last by meaning, far behind, and first by keywords. The blend weighs
    # that gap (0.65 x 0 + 0.35 x 1 = 0.35 against 10's 0.65) and keeps 10 first;
    # RRF sees a 1st and a 4th place (1/61 + 1/64), more than 10's lone 1st (1/61).
    cosine, raw = [0.50, 0.49, 0.48, 0.10], [0.0, 1.0, 1.1, 100.0]
    assert blend(*pool(cosine, raw))[1][0] == 10
    assert rrf(*pool(cosine, raw))[1][0] == 40


def test_no_keyword_match_keeps_the_order_by_meaning():
    cosine, ids, lexical, fused = rrf(*pool([0.9, 0.8], [0.0, 0.0]))
    assert ids.tolist() == [10, 20] and lexical is None and fused is None


def test_ties_keep_the_order_by_meaning():
    # 10 is first by meaning and second by keywords, 20 the reverse: equal sums.
    _, ids, _, _ = rrf(*pool([0.9, 0.8], [1.0, 2.0]))
    assert ids.tolist() == [10, 20]


def test_the_store_picks_its_fusion():
    assert set(FUSIONS) == {"blend", "rrf"}
    assert config.HYBRID_FUSION in FUSIONS and config.RRF_K == 60
    assert PgVectorStore(None, fusion="rrf").fusion == "rrf"
    assert PgVectorStore(None).fusion is None, "None reads config.HYBRID_FUSION at each search"
    with pytest.raises(ValueError, match="fusion"):
        PgVectorStore(None, fusion="weighted")


class SmallStore:
    """Far under the old 4,000-word limit, which used to send it whole."""

    total_words = 12

    def __init__(self):
        self.calls = []

    def __len__(self):
        return 2

    def search(self, query_vector, k, query=None, min_similarity=None):
        self.calls.append((k, min_similarity))
        return []


def test_the_whole_index_shortcut_is_gone(monkeypatch):
    monkeypatch.setattr("ingestion.embedder.embed", lambda texts: np.zeros((len(texts), config.EMBED_DIM)))
    store = SmallStore()
    pipeline.retrieve(store, "anything")
    assert store.calls == [(config.TOP_K, config.MIN_SIMILARITY)], "a top-k search with the floor, always"
    assert not hasattr(config, "FULL_CONTEXT_WORDS")


def test_the_fingerprint_names_the_fusion(monkeypatch):
    monkeypatch.setattr(config, "HYBRID_FUSION", "blend")
    assert answers.fusion_settings() == {"full_context_words": 4000}, "blend-era answer sets keep their fingerprint"
    monkeypatch.setattr(config, "HYBRID_FUSION", "rrf")
    assert answers.fusion_settings() == {"fusion": {"method": "rrf", "k": 60}}


def test_the_hybrid_row_is_filled():
    free, full = RESULTS / "hybrid_rrf_retrieval.json", RESULTS / "hybrid_rrf.json"
    if not free.exists():
        pytest.skip("run  python -m evaluation.retrieval_only rrf --answers 61a247df783e")
    paired = json.loads(free.read_text(encoding="utf-8"))["paired"]
    assert set(paired) == {"recall_at_5", "recall_at_10", "mrr", "ndcg_at_10"}, "both fusions reported"
    if not full.exists():
        pytest.skip('run  python -m evaluation.evaluate --name "Hybrid (RRF)" --out hybrid_rrf --order 15 --fusion rrf')
    result = json.loads(full.read_text(encoding="utf-8"))
    assert result["metrics"]["recall_at_5"]["n"] == 89 and "faithfulness" in result["metrics"]


def test_answers_can_be_held_to_bedrock(monkeypatch):
    """The two 4.5 reruns answer on one host, so only the fusion differs."""
    from backend.providers import groq_provider
    from backend.providers.base import ProviderError
    from backend.providers.groq_provider import GroqProvider

    monkeypatch.setattr(config, "ANSWER_HOST", "bedrock")
    monkeypatch.setenv(groq_provider.BEDROCK_ENV_VAR, "k")
    assert GroqProvider().candidates() == [("bedrock", "openai.gpt-oss-120b")]
    cheap = GroqProvider().for_stage("classify").candidates()
    assert cheap[0] == ("groq", config.GROQ_CHEAP_MODEL), "a model with no twin stays on Groq"
    monkeypatch.delenv(groq_provider.BEDROCK_ENV_VAR)
    with pytest.raises(ProviderError, match="not set"):
        GroqProvider().candidates()

