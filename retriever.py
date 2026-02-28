"""
Layer 6 — Retriever with Reranking
Retrieves candidate chunks from ChromaDB, then reranks using keyword-boost + relevance scoring.
"""

import re
import math
import logging
from collections import Counter
from embedder import get_embeddings
from vector_store import get_or_create_collection

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
CANDIDATE_MULTIPLIER = 3  # Fetch 3x candidates, then rerank to top_k


def _tokenize(text: str) -> list[str]:
    """Simple tokenizer — lowercase words only."""
    return re.findall(r'[a-z0-9]+', text.lower())


def _compute_keyword_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """
    Compute keyword overlap score between query and document.
    Uses a simplified BM25-like scoring.
    """
    if not query_tokens or not doc_tokens:
        return 0.0

    doc_freq = Counter(doc_tokens)
    doc_len = len(doc_tokens)
    avg_dl = 300  # approximate average doc length
    k1 = 1.5
    b = 0.75

    score = 0.0
    for term in set(query_tokens):
        tf = doc_freq.get(term, 0)
        if tf > 0:
            # BM25 term frequency component
            tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avg_dl))
            score += tf_norm

    # Normalize by query length
    return score / len(set(query_tokens)) if query_tokens else 0.0


def _highlight_evidence(text: str, query: str, max_sentences: int = 3) -> dict:
    """
    Extract the most relevant sentences from the chunk as evidence.

    Returns:
        Dict with 'snippet' (highlighted text) and 'highlight_sentences' (list of key sentences)
    """
    query_tokens = set(_tokenize(query))

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if not sentences:
        return {"snippet": text[:200], "highlight_sentences": []}

    # Score each sentence by keyword overlap
    scored = []
    for sent in sentences:
        sent_tokens = set(_tokenize(sent))
        overlap = len(query_tokens & sent_tokens)
        scored.append((overlap, sent.strip()))

    # Sort by relevance, take top N
    scored.sort(key=lambda x: x[0], reverse=True)
    highlights = [s for score, s in scored[:max_sentences] if score > 0]

    # If no keyword matches, take first few sentences
    if not highlights:
        highlights = [s.strip() for s in sentences[:max_sentences]]

    return {
        "snippet": text[:300].strip(),
        "highlight_sentences": highlights,
    }


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Retrieve and rerank the top-K most relevant document chunks.

    Process:
        1. Fetch top_k * 3 candidates from ChromaDB (vector search)
        2. Rerank using hybrid score = vector_similarity + keyword_boost
        3. Return top_k with evidence highlights

    Args:
        query: The user's query string.
        top_k: Number of final results to return.

    Returns:
        List of dicts with keys:
            'text', 'source', 'page', 'distance',
            'rerank_score', 'rank', 'snippet', 'highlight_sentences'
    """
    if not query or not query.strip():
        logger.warning("Empty query provided")
        return []

    # Step 1: Generate query embedding
    query_embedding = get_embeddings([query])[0]
    query_tokens = _tokenize(query)

    # Step 2: Fetch more candidates than needed (for reranking)
    n_candidates = min(top_k * CANDIDATE_MULTIPLIER, 20)
    collection = get_or_create_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_candidates,
        include=["documents", "metadatas", "distances"],
    )

    # Step 3: Score and rerank candidates
    candidates = []
    for i in range(len(results["documents"][0])):
        doc_text = results["documents"][0][i]
        distance = results["distances"][0][i]

        # Vector similarity score (convert distance to similarity, 0-1)
        vector_score = max(0, 1 - distance)

        # Keyword overlap score (0-1)
        doc_tokens = _tokenize(doc_text)
        keyword_score = _compute_keyword_score(query_tokens, doc_tokens)

        # Hybrid rerank score (70% vector + 30% keyword)
        rerank_score = (0.7 * vector_score) + (0.3 * min(keyword_score, 1.0))

        candidates.append({
            "text": doc_text,
            "source": results["metadatas"][0][i].get("source", "unknown"),
            "page": results["metadatas"][0][i].get("page", 0),
            "distance": distance,
            "vector_score": round(vector_score, 4),
            "keyword_score": round(keyword_score, 4),
            "rerank_score": round(rerank_score, 4),
        })

    # Step 4: Sort by rerank score (highest first)
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    # Step 5: Take top_k and add evidence highlights
    final_results = []
    for rank, doc in enumerate(candidates[:top_k], 1):
        evidence = _highlight_evidence(doc["text"], query)
        doc["rank"] = rank
        doc["snippet"] = evidence["snippet"]
        doc["highlight_sentences"] = evidence["highlight_sentences"]
        final_results.append(doc)

    logger.info(
        f"Retrieved {n_candidates} candidates, reranked to {len(final_results)} results "
        f"for query: '{query[:50]}...'"
    )
    if final_results:
        logger.info(
            f"  Top result: {final_results[0]['source']} p{final_results[0]['page']} "
            f"(rerank={final_results[0]['rerank_score']:.3f}, "
            f"vec={final_results[0]['vector_score']:.3f}, "
            f"kw={final_results[0]['keyword_score']:.3f})"
        )

    return final_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    results = retrieve("What are the launch vehicle options for small satellites?")
    for r in results:
        print(f"\n--- Rank {r['rank']} | {r['source']} p{r['page']} ---")
        print(f"  Rerank: {r['rerank_score']:.3f} (vec={r['vector_score']:.3f}, kw={r['keyword_score']:.3f})")
        print(f"  Highlights:")
        for h in r["highlight_sentences"]:
            print(f"    → {h[:120]}")
