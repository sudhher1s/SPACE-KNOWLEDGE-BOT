"""
Layer 3 — Embeddings
Generates vector embeddings using sentence-transformers/all-MiniLM-L6-v2.
"""

import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    """Load and cache the embedding model (singleton)."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        logger.info("Embedding model loaded successfully")
    return _model


def get_embeddings(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        batch_size: Batch size for encoding.

    Returns:
        List of embedding vectors (list of floats).
    """
    if not texts:
        logger.warning("No texts provided for embedding")
        return []

    model = get_model()
    logger.info(f"Generating embeddings for {len(texts)} texts...")

    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)

    # Convert numpy arrays to lists for ChromaDB compatibility
    embeddings_list = [emb.tolist() for emb in embeddings]

    logger.info(f"Generated {len(embeddings_list)} embeddings (dim={len(embeddings_list[0])})")
    return embeddings_list


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    sample_texts = [
        "Small satellite launch integration requirements",
        "Rideshare payload compatibility analysis",
        "NASA Launch Services Program overview",
    ]
    embeddings = get_embeddings(sample_texts)
    print(f"\nEmbedding count: {len(embeddings)}")
    print(f"Embedding dimension: {len(embeddings[0])}")
