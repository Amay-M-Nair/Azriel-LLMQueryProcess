"""The cross-encoder reranker (ROADMAP 5.1): the top 20 in, the best 5 out.

Search ranks each chunk by how near its vector is to the question's, both
embedded apart. A cross-encoder reads the question and one passage together
and scores the pair, which is slower but sees how the two words line up. So
search casts the wider net (`config.RERANK_CANDIDATES`) and the reranker picks
what the answer model is shown.

The model is `cross-encoder/ms-marco-MiniLM-L6-v2`, exported to ONNX by
`python -m tools.onnx_export reranker` (fp32 in `data/models/reranker`, int8 in
`data/models/reranker-int8`), and run with onnxruntime + tokenizers alone, as
on Render (0.7). `config.RERANKER` names the export; None turns reranking off.

The score each hit carries stays the search's cosine similarity: the reranker
changes the order only, as the keyword half of hybrid search does.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from utils import config

_models: dict[str, object] = {}


@dataclass
class Timing:
    """Seconds spent scoring, and how many (question, passage) pairs, since the start."""

    seconds: float = 0.0
    pairs: int = 0
    calls: list[float] = field(default_factory=list)

    def add(self, seconds: float, pairs: int) -> None:
        self.seconds += seconds
        self.pairs += pairs
        self.calls.append(seconds)


timing = Timing()


def model(name: str):
    if name not in _models:
        from tools.onnx_runtime import OnnxModel

        directory = config.DATA_DIR / "models" / name
        if not (directory / "model.onnx").exists():
            raise FileNotFoundError(f"no reranker export in {directory}: run `python -m tools.onnx_export reranker`")
        _models[name] = OnnxModel(directory, threads=config.RERANKER_THREADS)
    return _models[name]


def scores(question: str, passages: list[str], name: str | None = None) -> np.ndarray:
    """One relevance logit per passage, higher is better."""
    if not passages:
        return np.zeros(0, dtype=np.float32)
    started = time.perf_counter()
    logits = model(name or config.RERANKER).score([question] * len(passages), passages)
    timing.add(time.perf_counter() - started, len(passages))
    return np.asarray(logits, dtype=np.float32).reshape(len(passages), -1)[:, 0]


def rerank(question: str, hits: list[tuple], k: int, name: str | None = None) -> list[tuple]:
    """`hits` ((chunk, cosine) pairs, best first) re-ordered by the cross-encoder, cut to `k`.
    A stable sort, so equal scores keep the search's order."""
    if len(hits) <= 1:
        return hits[:k]
    logits = scores(question, [chunk.text for chunk, _ in hits], name)
    order = np.argsort(-logits, kind="stable")
    return [hits[i] for i in order[:k]]
