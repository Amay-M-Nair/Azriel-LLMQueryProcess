"""Retrieval: a question in, the chunks worth showing the model out.

The loading side that used to live here (`build_index`, the old app's upload
path into a FAISS store) went with the FAISS store (NEO, P5). Filings are
loaded by `db.ingest` and searched in Neon by `db.store.PgVectorStore`.
"""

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
    """
    k = config.TOP_K if k is None else k
    min_similarity = (
        config.MIN_SIMILARITY if min_similarity is None else min_similarity
    )

    if len(store) == 0:
        return []

    reranking = rerank and config.RERANKER is not None
    wanted = max(k, config.RERANK_CANDIDATES) if reranking else k
    query_vector = embedder.embed([question])[0]
    if filters is not None:                  # 4.3: only the filings the question asks about
        hits = store.search(query_vector, wanted, query=question, min_similarity=min_similarity, filters=filters)
    else:
        hits = store.search(query_vector, wanted, query=question, min_similarity=min_similarity)
    return reranker.rerank(question, hits, k) if reranking else hits
