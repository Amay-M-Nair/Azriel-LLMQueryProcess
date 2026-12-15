"""The cross-encoder reranker (ROADMAP 5.1): the top 20 in, the best 5 out.

Search ranks each chunk by how near its vector is to the question's, both
embedded apart. A cross-encoder reads the question and one passage together
and scores the pair, which is slower but sees how the two words line up. So
search casts the wider net (`config.RERANK_CANDIDATES`) and the reranker picks
what the answer model is shown.

`config.RERANKER` names an ONNX export under data/models/ (`python -m
tools.onnx_export <name>`), run with onnxruntime + tokenizers alone, as in
production (0.7, D12); None turns reranking off. The build uses
`mixedbread-ai/mxbai-rerank-xsmall-v1` (`reranker-mxbai`, the owner's choice,
2026-12-11); the first 5.1 run used `ms-marco-MiniLM-L6-v2` (`reranker`,
`reranker-int8`). With `config.RERANK_HEADER` each passage is read after a line
naming its filing (`header`).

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
            source = name.removesuffix("-int8")
            raise FileNotFoundError(f"no reranker export in {directory}: run `python -m tools.onnx_export {source}`"
                                    " (from server/)")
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


def header(ticker: str, form: str, fiscal_year: int, fiscal_period: str, section: str, text: str) -> str:
    """The passage as the reranker reads it: one line naming the filing, then the text.
    A passage alone does not say which company or year it is from; with this line every
    reranker measured did better (+0.02 to +0.06 recall@5, NEO 5.1)."""
    period = "full year" if fiscal_period == "FY" else fiscal_period
    where = f" | {section}" if section else ""
    return f"{ticker} {form}, fiscal {fiscal_year} {period}{where}\n{text}"


def passage(chunk) -> str:
    if not config.RERANK_HEADER:
        return chunk.text
    return header(chunk.ticker, chunk.form, chunk.fiscal_year, chunk.fiscal_period, chunk.section, chunk.text)


def rerank(question: str, hits: list[tuple], k: int, name: str | None = None,
           with_scores: bool = False) -> list[tuple]:
    """`hits` ((chunk, cosine) pairs, best first) re-ordered by the cross-encoder, cut to `k`.
    A stable sort, so equal scores keep the search's order. `with_scores` gives
    each chunk the cross-encoder's score in place of its cosine, for merging
    lists reranked against different questions (the split route, 6.1)."""
    if len(hits) <= 1 and not with_scores:
        return hits[:k]
    if not hits:
        return []
    logits = scores(question, [passage(chunk) for chunk, _ in hits], name)
    order = np.argsort(-logits, kind="stable")
    if with_scores:
        return [(hits[i][0], float(logits[i])) for i in order[:k]]
    return [hits[i] for i in order[:k]]
