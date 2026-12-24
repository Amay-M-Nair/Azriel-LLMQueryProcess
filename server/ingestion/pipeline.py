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
    passage: str | None = None,
    rerank_scores: bool = False,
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

    `passage` (5.3, HyDE) is a hypothetical answering passage: searched by its
    meaning, with the question's words for the keyword half, as one more list.

    `rerank_scores` gives each chunk the reranker's score in place of its
    cosine, so the split route (6.1) can merge lists reranked against
    different sub-questions. No effect with the reranker off.

    With more than one list, the reranker reads the RRF top
    `RERANK_CANDIDATES` (`config.EXPANSION_POOL` "rrf") or every chunk in any
    list ("union"), and keeps the best k.
    """
    k = config.TOP_K if k is None else k

    if len(store) == 0:
        return []

    reranking = rerank and config.RERANKER is not None
    wanted = max(k, config.RERANK_CANDIDATES) if reranking else k
    texts = [question, *queries, *([passage] if passage else [])]
    keywords = [question, *queries, *([question] if passage else [])]
    lists = search_lists(store, texts, wanted, min_similarity, filters, keywords=keywords)
    if len(lists) == 1:
        hits = lists[0]
    else:
        union = reranking and config.EXPANSION_POOL == "union"
        hits = fuse(lists, sum(map(len, lists)) if union else wanted)
    return reranker.rerank(question, hits, k, with_scores=rerank_scores) if reranking else hits[:k]


def pool(store, question: str, k: int, filters=None, queries: Sequence[str] = (),
         passage: str | None = None) -> list[tuple[Chunk, float]]:
    """`k` passages for the sorter to choose from (`backend.sorter`): the same searches as `retrieve`, each its own
    top `k`, taken in turns. No reranker: what a passage is worth is the sorter's to say."""
    if len(store) == 0:
        return []
    texts = [question, *queries, *([passage] if passage else [])]
    keywords = [question, *queries, *([question] if passage else [])]
    return interleave(search_lists(store, texts, k, filters=filters, keywords=keywords), k)


def interleave(lists: Sequence[list[tuple[Chunk, float]]], k: int) -> list[tuple[Chunk, float]]:
    """Each list's first, then each list's second, ..., each chunk once, the first k.
    Every search gets an equal share of the passages, best first."""
    out, seen = [], set()
    for rank in range(max((len(hits) for hits in lists), default=0)):
        for hits in lists:
            if rank < len(hits) and hits[rank][0].chunk_id not in seen:
                seen.add(hits[rank][0].chunk_id)
                out.append(hits[rank])
    return out[:k]


def search_lists(store, texts: Sequence[str], k: int, min_similarity: float | None = None,
                 filters=None, keywords: Sequence[str] | None = None) -> list[list[tuple[Chunk, float]]]:
    """One search per text, each its own top `k`, in the order given.

    The texts are embedded together, in one call. Each search is hybrid: the
    keyword half reads `keywords[i]`, by default the text its vector was made from.
    """
    min_similarity = config.MIN_SIMILARITY if min_similarity is None else min_similarity
    vectors = embedder.embed(list(texts))
    out = []
    for words, vector in zip(keywords or texts, vectors):
        if filters is not None:              # 4.3: only the filings the question asks about
            out.append(store.search(vector, k, query=words, min_similarity=min_similarity, filters=filters))
        else:
            out.append(store.search(vector, k, query=words, min_similarity=min_similarity))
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
