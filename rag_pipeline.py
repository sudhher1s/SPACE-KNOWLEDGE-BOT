"""
Layer 9 — RAG Pipeline
Combines retriever + prompt builder + Gemini LLM into a single pipeline.
"""

import logging

from retriever import retrieve
from prompt_builder import build_prompt, get_system_prompt
from llm_config import configure_llm, generate_response

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline for launch integration advisory."""

    def __init__(self, top_k: int = 5):
        """
        Initialize the RAG pipeline.

        Args:
            top_k: Number of document chunks to retrieve per query.
        """
        self.top_k = top_k
        self.model = configure_llm()
        self.system_prompt = get_system_prompt()
        logger.info(f"RAG Pipeline initialized (top_k={top_k})")

    def build_query(self, mission_params: dict) -> str:
        """
        Build a semantic search query from mission parameters.

        Args:
            mission_params: Dict of mission parameters.

        Returns:
            A natural-language query string.
        """
        query_parts = []

        if mission_params.get("payload_mass"):
            query_parts.append(f"{mission_params['payload_mass']} payload")

        if mission_params.get("orbit_type"):
            query_parts.append(f"{mission_params['orbit_type']} orbit")

        if mission_params.get("deployment_type"):
            query_parts.append(f"{mission_params['deployment_type']} deployment")

        if mission_params.get("risk_tolerance"):
            query_parts.append(f"{mission_params['risk_tolerance']} risk tolerance")

        query = (
            "small satellite launch integration requirements for "
            + ", ".join(query_parts)
            + " including launch vehicle compatibility, deployment method, "
            "licensing, and risk assessment"
        )

        logger.info(f"Search query: {query}")
        return query

    def run(self, mission_params: dict) -> str:
        """
        Execute the full RAG pipeline.

        Args:
            mission_params: Dict with mission details (payload_mass, orbit_type, etc.).

        Returns:
            Generated recommendation string from Gemini.
        """
        logger.info("=" * 50)
        logger.info("RAG PIPELINE — Executing")
        logger.info("=" * 50)

        # Step 1: Build search query
        query = self.build_query(mission_params)

        # Step 2: Retrieve relevant documents
        logger.info("🔍 Retrieving relevant documents...")
        retrieved_chunks = retrieve(query, top_k=self.top_k)

        if not retrieved_chunks:
            logger.warning("No documents retrieved. Generating response without context.")
            retrieved_chunks = [{"text": "No specific documentation found.", "source": "N/A", "page": 0}]

        logger.info(f"Retrieved {len(retrieved_chunks)} document chunks")

        # Step 3: Build prompt
        logger.info("📝 Building prompt...")
        user_prompt = build_prompt(mission_params, retrieved_chunks)

        # Step 4: Generate response
        logger.info("🤖 Generating recommendation via Gemini...")
        response = generate_response(self.model, self.system_prompt, user_prompt)

        logger.info("✅ Recommendation generated successfully")
        return response


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    pipeline = RAGPipeline()
    sample_params = {
        "payload_mass": "50 kg",
        "orbit_type": "LEO (Sun-Synchronous)",
        "power_requirement": "100W",
        "deployment_type": "CubeSat Deployer",
        "launch_timeline": "Q3 2025",
        "risk_tolerance": "Medium",
    }
    result = pipeline.run(sample_params)
    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    print(result)
