"""MiniLM vs bge-small-en-v1.5 (ROADMAP 4.6).

Done when: the row is filled and the winner is re-ingested. The rows are
`evaluation/results/embeddings_*.json` (`python -m evaluation.embeddings`).
The last check skips until they exist.
"""

import json

import numpy as np
import pytest

from evaluation import embeddings
from utils import config

pytestmark = pytest.mark.roadmap("4.6")


def test_the_judge_embeds_with_minilm_whatever_searches():
    # Grades are keyed by the judge's embedding model; following EMBED_MODEL
    # would re-grade every row on another scale the day the search model changes.
    assert config.JUDGE_EMBED_MODEL == "sentence-transformers/all-MiniLM-L6-v2"


def test_bge_is_cls_pooled_and_reads_512_tokens():
    try:
        model = embeddings.bge_model()
    except OSError:
        pytest.skip("bge-small-en-v1.5 is not in the local Hugging Face cache")
    assert model.max_seq_length == 512
    assert model[1].pooling_mode == "cls"
    v = model.encode(["Total net sales", embeddings.BGE_INSTRUCTION + "What were net sales?"])
    assert v.shape == (2, config.EMBED_DIM)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


def test_int8_keeps_the_order_it_was_given():
    class Fake:
        def embed(self, texts):
            out = np.zeros((len(texts), config.EMBED_DIM), np.float32)
            out[:, 0] = [len(t) for t in texts]
            return out

    int8 = embeddings.Int8.__new__(embeddings.Int8)
    int8.model = Fake()
    texts = ["ccc", "a", "bbbbb", "dd", "e" * 9]
    got = int8.encode(texts, batch_size=2)
    assert got[:, 0].tolist() == [3, 1, 5, 2, 9]


def test_passage_vectors_are_cached_by_their_texts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    calls = []

    class Fake:
        def encode(self, texts, batch_size):
            calls.append(len(texts))
            return np.ones((len(texts), 3))

    first = embeddings.passage_vectors("fake", Fake(), ["a", "b"])
    again = embeddings.passage_vectors("fake", Fake(), ["a", "b"])
    other = embeddings.passage_vectors("fake", Fake(), ["a", "c"])
    assert calls == [2, 2] and first.dtype == np.float32
    assert np.array_equal(first, again) and other.shape == (2, 3)


def test_four_rows_exist():
    paths = [config.PROJECT_ROOT / "evaluation" / "results" / f"embeddings_{name}.json" for name in embeddings.ROWS]
    if not all(p.exists() for p in paths):
        pytest.skip("run  python -m evaluation.embeddings --answers 61a247df783e")
    minilm = json.loads(paths[0].read_text(encoding="utf-8"))
    recursive = json.loads((paths[0].parent / "chunking_recursive.json").read_text(encoding="utf-8"))
    # Same chunks, vectors, queries and filters: 4.4's recursive row, repeated.
    assert minilm["per_case"] == recursive["per_case"]
    for p in paths:
        result = json.loads(p.read_text(encoding="utf-8"))
        assert result["metrics"]["recall_at_5"]["n"] == 89
        assert set(result["paired_vs_minilm"]) == {"recall_at_5", "recall_at_10", "mrr", "ndcg_at_10"}


def test_the_winner_is_chosen_and_in_use():
    # 4.6 stays unticked until the owner names the winner (NEO.md, 4.6).
    if embeddings.WINNER is None:
        pytest.skip("the owner has not picked the winner yet")
    assert embeddings.MODELS[embeddings.WINNER].startswith(config.EMBED_MODEL)
