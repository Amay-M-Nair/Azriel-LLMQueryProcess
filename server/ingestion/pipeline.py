"""Retrieval: a question in, the chunks worth showing the model out.

The loading side that used to live here (`build_index`, the old app's upload
path into a FAISS store) went with the FAISS store (NEO, P5). Filings are
loaded by `db.ingest` and searched in Neon by `db.store.PgVectorStore`.
"""

from ingestion import embedder
from ingestion.chunker import Chunk
from utils import config


def retrieve(
    store,
    question: str,
    k: int | None = None,
    min_similarity: float | None = None,
    filters=None,
) -> list[tuple[Chunk, float]]:
    """Pull the chunks worth showing the model.

    `store` is anything with the pipeline's store interface
    (`backend.query_processor.Store`): `db.store.PgVectorStore` in the service
    and the evaluation.

    When the whole index is small enough to fit in a prompt, retrieval is
    skipped entirely and everything is returned. Retrieval exists to compress
    a corpus that cannot fit in the context window; running it over a two-page
    document only creates a chance to drop the answer.
    """
    k = config.TOP_K if k is None else k
    min_similarity = (
        config.MIN_SIMILARITY if min_similarity is None else min_similarity
    )

    if len(store) == 0:
        return []

    query_vector = embedder.embed([question])[0]

    if store.total_words <= config.FULL_CONTEXT_WORDS:
        # Small enough to send whole - rank for readable citation order only.
        return store.search(query_vector, len(store), query=question)

    if filters is not None:                  # 4.3: only the filings the question asks about
        return store.search(query_vector, k, query=question, min_similarity=min_similarity, filters=filters)
    return store.search(query_vector, k, query=question, min_similarity=min_similarity)
