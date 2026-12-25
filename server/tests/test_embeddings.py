"""The search model (ROADMAP 4.6): built as bge was trained to be, and the only one the stored vectors may come from."""

import json
from pathlib import Path

import numpy as np
import pytest

from db import ingest
from db.store import WrongEmbedModel, check_embed_model
from ingestion import embedder
from ingestion.onnx_embedder import OnnxEmbedder
from tests.test_db_ingest import fake_embed, make_source
from utils import config

pytestmark = pytest.mark.roadmap("4.6")


def test_the_model_is_cls_pooled_and_reads_a_whole_chunk():
    model = embedder.get_model()
    assert model[1].pooling_mode == "cls" and model.max_seq_length == config.EMBED_MAX_TOKENS
    assert config.CHUNK_WORDS * 1.45 < config.EMBED_MAX_TOKENS, "about 1.3 tokens a word, with headroom"
    vectors = embedder.embed(["Total net sales", "What were net sales?"])
    assert vectors.shape == (2, config.EMBED_DIM) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert embedder.embed([]).shape == (0, config.EMBED_DIM)


def test_the_judge_keeps_its_own_model():
    # Grades are keyed by the judge's embedding model: following EMBED_MODEL would re-grade every row.
    assert config.JUDGE_EMBED_MODEL == "sentence-transformers/all-MiniLM-L6-v2" != config.EMBED_MODEL


def test_a_database_embedded_with_another_model_is_refused(neon_migrated, tmp_path):
    neon_migrated.execute("TRUNCATE filings, tables, eval_runs CASCADE")
    ingest.ingest(neon_migrated, [make_source(tmp_path, "0000320193-25-000071", "10-Q", 2025, "Q3")], embed=fake_embed)
    check_embed_model(neon_migrated)
    neon_migrated.execute("UPDATE filings SET embed_model = 'another/model'")
    with pytest.raises(WrongEmbedModel, match="another/model"):
        check_embed_model(neon_migrated)


def test_the_model_still_gives_the_vectors_the_database_was_filled_with():
    """The deployed image checks its exported model against the same file (checks.yml)."""
    known = json.loads((Path(__file__).parent / "known_vectors.json").read_text(encoding="utf-8"))
    assert np.abs(embedder.embed(known["texts"]) - np.array(known["vectors"])).max() < 1e-4


def test_the_exported_model_hands_vectors_back_in_order():
    """It takes texts in batches of like length."""
    model = OnnxEmbedder.__new__(OnnxEmbedder)
    model._batch = lambda texts: np.array([[len(t), 1.0] for t in texts], dtype="float32")
    texts = ["x" * n for n in (40, 3, 17, *range(1, 40))]
    assert model.embed(texts)[:, 0].tolist() == [len(t) for t in texts]


def test_where_there_is_no_pytorch_the_exported_model_embeds(monkeypatch):
    class Exported:
        def embed(self, texts):
            return np.ones((len(texts), config.EMBED_DIM), dtype="float64")

    monkeypatch.setattr(config, "EMBED_ONNX", "/app/model")
    monkeypatch.setattr(embedder, "exported", lambda: Exported())
    monkeypatch.setattr(embedder, "get_model", lambda: pytest.fail("PyTorch was loaded"))
    vectors = embedder.embed(["Net sales?"])
    assert vectors.shape == (1, config.EMBED_DIM) and vectors.dtype == np.float32
