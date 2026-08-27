"""Day 7/8: embed every chunk from all three chunkers with both bge-small (dense)
and BM25 (sparse) vectors, and index into Qdrant — one collection per chunker, each
holding both named vectors so dense search, BM25 search, and RRF fusion can all run
against the same points. Idempotent — point IDs are a deterministic hash of chunk_id,
so re-running just overwrites the same points.

Run: python scripts/day7_embed_and_index.py
"""

import json
import logging

from qdrant_client.models import PointStruct

from filinglens.config import DATA_DIR
from filinglens.index.embedder import embed, get_embedder
from filinglens.index.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    collection_name,
    embed_documents,
    ensure_collection,
    get_client,
    get_sparse_embedder,
    point_id_for,
)
from filinglens.ingestion.chunkers import CHUNKERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BATCH_SIZE = 64
VECTOR_SIZE = 384  # bge-small-en-v1.5


def load_chunks(chunker_name: str) -> list[dict]:
    chunks = []
    chunks_dir = DATA_DIR / "chunks"
    for path in sorted(chunks_dir.glob(f"*_{chunker_name}.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))
    return chunks


def index_chunker(chunker_name: str) -> None:
    chunks = load_chunks(chunker_name)
    logger.info("[%s] %d chunks to index", chunker_name, len(chunks))

    collection = collection_name(chunker_name)
    ensure_collection(collection, vector_size=VECTOR_SIZE)
    client = get_client()

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        dense_vectors = embed(texts)
        sparse_vectors = embed_documents(texts)
        points = [
            PointStruct(
                id=point_id_for(c["chunk_id"]),
                vector={DENSE_VECTOR_NAME: dense.tolist(), SPARSE_VECTOR_NAME: sparse},
                payload=c,
            )
            for c, dense, sparse in zip(batch, dense_vectors, sparse_vectors)
        ]
        client.upsert(collection_name=collection, points=points)
        logger.info("[%s] indexed %d/%d", chunker_name, min(i + BATCH_SIZE, len(chunks)), len(chunks))


def main():
    get_embedder()  # warm both models once before the loop
    get_sparse_embedder()
    for chunker_name in CHUNKERS:
        index_chunker(chunker_name)

    print()
    client = get_client()
    for chunker_name in CHUNKERS:
        info = client.get_collection(collection_name(chunker_name))
        print(f"{chunker_name}: {info.points_count} points in Qdrant")


if __name__ == "__main__":
    main()
