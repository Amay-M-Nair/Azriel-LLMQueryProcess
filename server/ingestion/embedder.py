"""Turn text into vectors.

An embedding is a list of 384 numbers representing a piece of text's meaning.
Two texts about the same thing end up with vectors pointing in a similar
direction, which is what makes search-by-meaning possible.

Each model is built by sentence-transformers from its three parts (the
transformer, pooling, unit length) as listed in `SPECS`, rather than read
from whatever config the local cache happens to hold. The cached copy of
bge-small-en-v1.5 has no pooling config, and sentence-transformers then
mean-pools it, quietly making a different model from the one bge was trained
to be (NEO.md, 4.6). Built this way, MiniLM's vectors match the ones the
LangChain wrapper produced before 4.6 (checked against 4.4's cached vectors).

The import is deferred: it pulls in torch, which takes ~20s, and the web app
should start instantly and pay that on the first embed instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from utils import config

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

# English averages roughly 1.3 sub-word tokens per word; leave headroom so a
# chunk of technical text doesn't quietly cross the limit.
TOKENS_PER_WORD = 1.45


class Spec(NamedTuple):
    pooling: str        # how token vectors become one: "mean" or "cls"
    max_tokens: int     # what the model reads; the rest of a chunk is never seen


SPECS = {
    config.MINILM: Spec("mean", 256),
    config.BGE_SMALL: Spec("cls", 512),
}

_models: dict[str, "SentenceTransformer"] = {}


def _build(name: str, local_only: bool) -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer

    spec = SPECS[name]
    options = {"local_files_only": True} if local_only else {}
    body = Transformer(name, max_seq_length=spec.max_tokens, model_kwargs=options, processor_kwargs=options)
    pool = Pooling(body.get_embedding_dimension(), pooling_mode=spec.pooling)
    return SentenceTransformer(modules=[body, pool, Normalize()], device=_device())


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model(name: str | None = None) -> "SentenceTransformer":
    """Load an embedding model once and reuse it (it is slow to construct).

    `local_files_only` is not an optimisation. sentence-transformers contacts
    the HuggingFace hub to check for a newer revision even when the weights
    are cached, and a slow hub blocks startup for minutes with nothing
    printed, which looks exactly like the application having frozen.
    """
    name = name or config.EMBED_MODEL
    if name not in _models:
        try:
            _models[name] = _build(name, local_only=True)
        except OSError:
            # Not cached yet - this is the download, and it is meant to take a while.
            _models[name] = _build(name, local_only=False)
    return _models[name]


def max_input_words(name: str | None = None) -> int:
    """How many words the embedding model can actually see in one chunk.

    Anything past this is silently truncated - the text still reaches the
    answering model, but contributes nothing to whether the chunk is found.
    """
    return int(SPECS[name or config.EMBED_MODEL].max_tokens / TOKENS_PER_WORD)


def embed(texts: list[str], batch_size: int = 32, progress: bool = False, model: str | None = None) -> np.ndarray:
    """Embed a list of strings into a (len(texts), dim) float32 array.

    Vectors are unit-normalised, so a dot product between two of them is
    exactly their cosine similarity. Questions and passages are embedded
    alike: 4.6 found bge's query instruction no better on the golden set.
    """
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype="float32")
    vectors = get_model(model).encode(list(texts), batch_size=batch_size, show_progress_bar=progress)
    return np.asarray(vectors, dtype="float32")
