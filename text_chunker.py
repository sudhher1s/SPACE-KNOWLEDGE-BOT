"""
Layer 2 — Text Chunking
Splits extracted document text into overlapping chunks for embedding.
"""

import logging

logger = logging.getLogger(__name__)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split a text string into overlapping chunks.

    Args:
        text: The input text to split.
        chunk_size: Maximum characters per chunk.
        overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size

        # If not at the end, try to break at a sentence or word boundary
        if end < text_length:
            # Look for the last period, newline, or space within the chunk
            for sep in [". ", ".\n", "\n\n", "\n", " "]:
                last_sep = text.rfind(sep, start, end)
                if last_sep > start:
                    end = last_sep + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start forward by (chunk_size - overlap)
        start += chunk_size - overlap

    return chunks


def chunk_documents(documents: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Chunk a list of document dicts, preserving metadata.

    Args:
        documents: List of dicts with 'text', 'source', 'page' keys.

    Returns:
        List of dicts with 'text', 'source', 'page', 'chunk_id' keys.
    """
    chunked_docs = []
    total_chunks = 0

    for doc in documents:
        chunks = chunk_text(doc["text"], chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            chunked_docs.append({
                "text": chunk,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": f"{doc['source']}_p{doc['page']}_c{i}",
            })
            total_chunks += 1

    logger.info(f"Created {total_chunks} chunks from {len(documents)} document pages")
    return chunked_docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    from data_loader import load_documents

    docs = load_documents()
    chunked = chunk_documents(docs)
    print(f"\nTotal chunks: {len(chunked)}")
    if chunked:
        print(f"\nSample chunk ({chunked[0]['chunk_id']}):")
        print(chunked[0]["text"][:300])
