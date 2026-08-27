import uuid

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Modifier, SparseVector, SparseVectorParams, VectorParams

from filinglens.config import QDRANT_URL

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
SPARSE_MODEL_NAME = "Qdrant/bm25"

# Fixed namespace so point IDs are a deterministic function of chunk_id — re-indexing
# just overwrites the same point instead of creating duplicates.
UUID_NAMESPACE = uuid.UUID("2f1b2b2a-1a1a-4a4a-9a9a-123456789012")

_client: QdrantClient | None = None
_sparse_model: SparseTextEmbedding | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


def ensure_collection(name: str, vector_size: int) -> None:
    """Create a collection with both a named dense vector (bge-small, cosine) and a
    named sparse vector (BM25, IDF-modified) so dense and BM25 search can run against
    the same points without a second collection."""
    client = get_client()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE)},
            sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
        )


def collection_name(chunker_name: str) -> str:
    """During the Day 10 bake-off we keep one collection per chunker to compare them;
    once a winner is picked, production indexing writes to a single `filings`
    collection instead (see docs/decisions.md)."""
    return f"filinglens_{chunker_name}"


def point_id_for(chunk_id: str) -> str:
    return str(uuid.uuid5(UUID_NAMESPACE, chunk_id))


def get_sparse_embedder() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        _sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    return _sparse_model


def embed_documents(texts: list[str]) -> list[SparseVector]:
    """BM25 term weights for indexing — includes document-length normalization."""
    embeddings = get_sparse_embedder().embed(texts)
    return [SparseVector(indices=e.indices.tolist(), values=e.values.tolist()) for e in embeddings]


def embed_query(text: str) -> SparseVector:
    """BM25 term weights for a query — IDF-only, no document-length normalization,
    matching BM25's asymmetric treatment of queries vs documents."""
    embedding = next(get_sparse_embedder().query_embed(text))
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())
