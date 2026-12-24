"""Retrieval: a question in, the passages worth reading out."""

from collections.abc import Sequence

from ingestion import embedder
from ingestion.chunker import Chunk
from utils import config


def retrieve(store, question: str, k: int, filters=None, passage: str | None = None) -> list[tuple[Chunk, float]]:
    """The best `k` passages for `question`, kept to `filters`. A hypothetical answering `passage` (HyDE) is searched
    too, by its meaning and the question's words, and the two lists take turns."""
    if len(store) == 0:
        return []
    vectors = embedder.embed([question, *([passage] if passage else [])])
    return interleave([store.search(vector, k, query=question, min_similarity=config.MIN_SIMILARITY, filters=filters)
                       for vector in vectors], k)


def interleave(lists: Sequence[list[tuple[Chunk, float]]], k: int) -> list[tuple[Chunk, float]]:
    """Each list's first, then each list's second, ..., each chunk once, the first k."""
    out, seen = [], set()
    for rank in range(max((len(hits) for hits in lists), default=0)):
        for hits in lists:
            if rank < len(hits) and hits[rank][0].chunk_id not in seen:
                seen.add(hits[rank][0].chunk_id)
                out.append(hits[rank])
    return out[:k]
