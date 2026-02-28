"""
Layer 4 — Vector Database
ChromaDB-backed persistent vector store for NASA launch documentation.
"""

import os
import logging
import chromadb

logger = logging.getLogger(__name__)

PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vector_store")
COLLECTION_NAME = "nasa_launch_docs"


def get_client() -> chromadb.PersistentClient:
    """Create and return a persistent ChromaDB client."""
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    logger.info(f"ChromaDB client initialized at: {PERSIST_DIR}")
    return client


def get_or_create_collection(client: chromadb.PersistentClient = None) -> chromadb.Collection:
    """Get or create the NASA launch docs collection."""
    if client is None:
        client = get_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "NASA Launch Services documentation embeddings"},
    )
    logger.info(f"Collection '{COLLECTION_NAME}' ready — {collection.count()} documents")
    return collection


def add_documents(
    texts: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    ids: list[str],
    collection: chromadb.Collection = None,
    batch_size: int = 500,
) -> None:
    """
    Add documents with embeddings to the ChromaDB collection.

    Args:
        texts: List of text chunks.
        embeddings: Corresponding embedding vectors.
        metadatas: Metadata dicts for each chunk.
        ids: Unique IDs for each chunk.
        collection: ChromaDB collection (auto-created if None).
        batch_size: Number of records per insert batch.
    """
    if collection is None:
        collection = get_or_create_collection()

    total = len(texts)
    logger.info(f"Adding {total} documents to collection...")

    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        collection.add(
            documents=texts[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
        )
        logger.info(f"  Inserted batch {i}–{end} ({end}/{total})")

    logger.info(f"All {total} documents added. Collection now has {collection.count()} documents.")


def query_collection(
    query_embedding: list[float],
    n_results: int = 5,
    collection: chromadb.Collection = None,
) -> dict:
    """
    Query the collection with an embedding vector.

    Args:
        query_embedding: The query embedding vector.
        n_results: Number of results to return.
        collection: ChromaDB collection (auto-created if None).

    Returns:
        ChromaDB query results dict.
    """
    if collection is None:
        collection = get_or_create_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    logger.info(f"Query returned {len(results['documents'][0])} results")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    client = get_client()
    collection = get_or_create_collection(client)
    print(f"Collection '{COLLECTION_NAME}' has {collection.count()} documents")
