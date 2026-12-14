"""Retrieval: a question in, the chunks worth showing the model out.

The loading side that used to live here (`build_index`, the old app's upload
path into a FAISS store) went with the FAISS store (NEO, P5). Filings are
loaded by `db.ingest` and searched in Neon by `db.store.PgVectorStore`.
"""

from collections.abc import Sequence

from ingestion import embedder
from ingestion.chunker import Chunk
from utils import config
from vectorstore import reranker


def retrieve(
    store,
    question: str,
    k: int | None = None,
    min_similarity: float | None = None,
    filters=None,
    rerank: bool = True,
    queries: Sequence[str] = (),
) -> list[tuple[Chunk, float]]:
    """Pull the chunks worth showing the model.

    `store` is anything with the pipeline's store interface
    (`backend.query_processor.Store`): `db.store.PgVectorStore` in the service
    and the evaluation.

    Always a top-k search. The old app's shortcut, sending the whole index
    when it held under 4,000 words (`FULL_CONTEXT_WORDS`), went in 4.5: an
    index of SEC filings is never that small.

    With a reranker on (`config.RERANKER`, 5.1) the search takes
    `config.RERANK_CANDIDATES` chunks and the reranker keeps the best k;
    `rerank=False` skips it, for a comparison against search alone.

    `queries` (5.2, multi-query) are more ways to search for the question:
    each is searched like it, within the same filters, and the lists are fused
    with RRF (`fuse`). The reranker still reads the question itself.
    """
    k = config.TOP_K if k is None else k

    if len(store) == 0:
        return []

    reranking = rerank and config.RERANKER is not None
    wanted = max(k, config.RERANK_CANDIDATES) if reranking else k
    lists = search_lists(store, [question, *queries], wanted, min_similarity, filters)
    hits = fuse(lists, wanted) if len(lists) > 1 else lists[0]
    return reranker.rerank(question, hits, k) if reranking else hits


def search_lists(store, texts: Sequence[str], k: int, min_similarity: float | None = None,
                 filters=None) -> list[list[tuple[Chunk, float]]]:
    """One search per text, each its own top `k`, in the order given.

    The texts are embedded together, in one call. Each search is hybrid on its
    own text: the keyword half reads the same words the vector was made from.
    """
    min_similarity = config.MIN_SIMILARITY if min_similarity is None else min_similarity
    vectors = embedder.embed(list(texts))
    out = []
    for text, vector in zip(texts, vectors):
        if filters is not None:              # 4.3: only the filings the question asks about
            out.append(store.search(vector, k, query=text, min_similarity=min_similarity, filters=filters))
        else:
            out.append(store.search(vector, k, query=text, min_similarity=min_similarity))
    return out


def fuse(lists: Sequence[list[tuple[Chunk, float]]], k: int) -> list[tuple[Chunk, float]]:
    """Reciprocal rank fusion across searches (ROADMAP 5.2), the best `k`.

    A chunk scores 1/(RRF_K + rank) in each list it is in (rank from 1), summed,
    as 4.5 fuses the two halves of one search. Ties go to the chunk ranked
    higher in the earlier list, so the question's own order wins a tie. The
    score each hit carries is the cosine from the first list it appears in.
    """
    score: dict[str, float] = {}
    first: dict[str, tuple[int, int]] = {}
    hit: dict[str, tuple[Chunk, float]] = {}
    for n, hits in enumerate(lists):
        for rank, (chunk, cosine) in enumerate(hits, 1):
            key = chunk.chunk_id
            score[key] = score.get(key, 0.0) + 1.0 / (config.RRF_K + rank)
            if key not in hit:
                hit[key], first[key] = (chunk, cosine), (n, rank)
    order = sorted(hit, key=lambda key: (-score[key], first[key]))
    return [hit[key] for key in order[:k]]
