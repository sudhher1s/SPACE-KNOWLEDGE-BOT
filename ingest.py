"""
Layer 5 — Knowledge Base Builder (Ingestion Pipeline)
Orchestrates: load → chunk → embed → store
"""

import logging
import sys

from data_loader import load_documents
from text_chunker import chunk_documents
from embedder import get_embeddings
from vector_store import get_client, get_or_create_collection, add_documents

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ingestion.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def run_ingestion() -> None:
    """Execute the full ingestion pipeline: load → chunk → embed → store."""

    logger.info("=" * 60)
    logger.info("INGESTION PIPELINE — AI Launch Integration Advisor")
    logger.info("=" * 60)

    # ── Step 1: Load documents ──
    logger.info("\n📄 STEP 1: Loading documents...")
    documents = load_documents()
    if not documents:
        logger.error("No documents loaded. Aborting ingestion.")
        sys.exit(1)
    logger.info(f"Loaded {len(documents)} document pages")

    # ── Step 2: Chunk documents ──
    logger.info("\n✂️  STEP 2: Chunking documents...")
    chunked_docs = chunk_documents(documents)
    if not chunked_docs:
        logger.error("No chunks created. Aborting ingestion.")
        sys.exit(1)
    logger.info(f"Created {len(chunked_docs)} text chunks")

    # ── Step 3: Generate embeddings ──
    logger.info("\n🔢 STEP 3: Generating embeddings...")
    texts = [doc["text"] for doc in chunked_docs]
    embeddings = get_embeddings(texts)
    logger.info(f"Generated {len(embeddings)} embeddings")

    # ── Step 4: Store in ChromaDB ──
    logger.info("\n💾 STEP 4: Storing in ChromaDB...")
    client = get_client()
    collection = get_or_create_collection(client)

    # Clear existing data to avoid duplicates on re-ingestion
    if collection.count() > 0:
        logger.info(f"Clearing {collection.count()} existing documents...")
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)
        logger.info("Existing data cleared")

    metadatas = [{"source": doc["source"], "page": doc["page"]} for doc in chunked_docs]
    ids = [doc["chunk_id"] for doc in chunked_docs]

    add_documents(
        texts=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
        collection=collection,
    )

    # ── Summary ──
    logger.info("\n" + "=" * 60)
    logger.info("✅ INGESTION COMPLETE")
    logger.info(f"   Documents loaded : {len(documents)} pages")
    logger.info(f"   Chunks created   : {len(chunked_docs)}")
    logger.info(f"   Embeddings stored : {collection.count()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_ingestion()
