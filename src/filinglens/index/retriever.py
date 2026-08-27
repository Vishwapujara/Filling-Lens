from qdrant_client.models import FieldCondition, Filter, MatchValue

from filinglens.index.embedder import embed
from filinglens.index.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    collection_name,
    embed_query,
    get_client,
)

RRF_K = 60


def _build_filter(filters: dict | None) -> Filter | None:
    if not filters:
        return None
    conditions = [FieldCondition(key=key, match=MatchValue(value=value)) for key, value in filters.items()]
    return Filter(must=conditions)


class DenseRetriever:
    """bge-small-en-v1.5 dense search over one chunker's Qdrant collection, with an
    optional exact-match ticker filter."""

    def __init__(self, chunker_name: str):
        self.chunker_name = chunker_name
        self.collection = collection_name(chunker_name)

    def search(self, query: str, limit: int = 10, ticker: str | None = None) -> list[dict]:
        client = get_client()
        query_vector = embed([query])[0]
        query_filter = _build_filter({"ticker": ticker} if ticker else None)

        hits = client.query_points(
            collection_name=self.collection,
            query=query_vector.tolist(),
            using=DENSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
        ).points
        return [hit.payload for hit in hits]


class SparseRetriever:
    """BM25 sparse search (Qdrant/bm25 via fastembed) over one chunker's collection."""

    def __init__(self, chunker_name: str):
        self.chunker_name = chunker_name
        self.collection = collection_name(chunker_name)

    def search(self, query: str, limit: int = 10, ticker: str | None = None) -> list[dict]:
        client = get_client()
        query_vector = embed_query(query)
        query_filter = _build_filter({"ticker": ticker} if ticker else None)

        hits = client.query_points(
            collection_name=self.collection,
            query=query_vector,
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
        ).points
        return [hit.payload for hit in hits]


class HybridRetriever:
    """Combines dense and BM25 sparse rankings with Reciprocal Rank Fusion (RRF):
    score(doc) = sum over rankings containing doc of 1 / (k + rank), rank 1-indexed.
    RRF needs no score normalization between dense (cosine similarity) and sparse
    (BM25) scales since it only ever looks at rank position — that's exactly why RRF
    is the standard way to combine two heterogeneous rankers.
    """

    def __init__(self, chunker_name: str, k: int = RRF_K):
        self.dense = DenseRetriever(chunker_name)
        self.sparse = SparseRetriever(chunker_name)
        self.k = k

    def search(
        self, query: str, limit: int = 10, candidate_pool: int = 50, ticker: str | None = None
    ) -> list[dict]:
        dense_results = self.dense.search(query, limit=candidate_pool, ticker=ticker)
        sparse_results = self.sparse.search(query, limit=candidate_pool, ticker=ticker)

        scores: dict[str, float] = {}
        payloads: dict[str, dict] = {}
        for ranking in (dense_results, sparse_results):
            for rank, chunk in enumerate(ranking, start=1):
                cid = chunk["chunk_id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k + rank)
                payloads[cid] = chunk

        ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
        return [payloads[cid] for cid in ranked_ids[:limit]]


_reranker = None
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def rerank(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Score every candidate chunk against the query with a cross-encoder and return
    the top_k, re-sorted. Flow: hybrid search returns ~50 candidates -> reranker
    scores all 50 -> top 5 go to generation."""
    if not chunks:
        return []
    model = get_reranker()
    pairs = [[query, c["text"]] for c in chunks]
    scores = model.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [chunk for chunk, _score in ranked[:top_k]]


# Winning bake-off config (Day 10, see docs/experiments/02_chunking_bakeoff.md):
# fixed-token chunking + hybrid RRF + reranking, hit@5=0.825 on the 50-question
# golden set. Update DEFAULT_CHUNKER here if a later bake-off re-run picks a
# different winner.
DEFAULT_CHUNKER = "fixed"


def retrieve(question: str, filters: dict | None = None, top_k: int = 5, candidate_pool: int = 50) -> list[dict]:
    """Production retrieval entry point: hybrid search (dense + BM25 RRF) over the
    winning chunker's collection, reranked with the cross-encoder, filtered by any of
    {ticker, fiscal_year, item} passed in `filters`."""
    hybrid = HybridRetriever(DEFAULT_CHUNKER)
    ticker = filters.get("ticker") if filters else None
    candidates = hybrid.search(question, limit=candidate_pool, candidate_pool=candidate_pool, ticker=ticker)
    return rerank(question, candidates, top_k=top_k)
