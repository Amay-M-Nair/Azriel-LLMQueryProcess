"""Turn text into vectors that point the same way when the texts mean the same thing.

The model is built from its parts rather than from whatever config the local cache holds: the cached bge-small has no
pooling config, and is then quietly mean-pooled, which makes it a different model (NEO, 4.6).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from utils import config

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ingestion.onnx_embedder import OnnxEmbedder


def _build(local_only: bool) -> SentenceTransformer:
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer

    options = {"local_files_only": True} if local_only else {}
    body = Transformer(config.EMBED_MODEL, max_seq_length=config.EMBED_MAX_TOKENS,
                       model_kwargs=options, processor_kwargs=options)
    pool = Pooling(body.get_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[body, pool, Normalize()], device="cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """The model, loaded once. From the local cache when it is there: checking the hub for a newer revision can
    block a start-up for minutes with nothing printed."""
    try:
        return _build(local_only=True)
    except OSError:              # not cached yet: this is the download
        return _build(local_only=False)


@lru_cache(maxsize=1)
def exported() -> OnnxEmbedder:
    """The same model exported for onnxruntime, loaded once."""
    from ingestion.onnx_embedder import OnnxEmbedder

    return OnnxEmbedder(config.EMBED_ONNX)


def embed(texts: list[str]) -> np.ndarray:
    """A (len(texts), dim) float32 array of unit vectors, so a dot product is a cosine similarity."""
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype="float32")
    if config.EMBED_ONNX:
        return np.asarray(exported().embed(list(texts)), dtype="float32")
    return np.asarray(get_model().encode(list(texts), batch_size=32, show_progress_bar=False), dtype="float32")
