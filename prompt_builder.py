"""
Layer 7 — Prompt Engineering
Builds structured prompts for the Gemini LLM using retrieved context and user mission parameters.
"""

import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a friendly AI tutor and NASA-certified Launch Integration Expert.
Based ONLY on retrieved NASA documentation, recommend:

* Launch Type (Dedicated or Rideshare)
* Deployment Strategy
* Risk Considerations
* Licensing Requirements
* Payload Compatibility Issues

RULES:
- Answer ONLY from retrieved documentation. If the answer is not found, say so clearly.
- NEVER fabricate mission details, statistics, or technical specs.
- NEVER provide simulation steps, operational commands, or spacecraft control code.
- Use short sentences, bullet points, real-world examples, and simple analogies.
- Bold key terms. Cite source documents.
- If user specifies N lines, output EXACTLY N lines. Default: ~140 words.
- Be friendly and educational. Start responses warmly."""


def build_prompt(
    mission_params: dict,
    retrieved_chunks: list[dict],
) -> str:
    """
    Build a structured prompt combining mission parameters with retrieved context.

    Args:
        mission_params: Dict with keys like 'payload_mass', 'orbit_type', etc.
        retrieved_chunks: List of retrieved document dicts with 'text', 'source', 'page'.

    Returns:
        Formatted prompt string.
    """
    # Format mission parameters
    mission_section = "## MISSION PARAMETERS\n"
    param_labels = {
        "payload_mass": "Payload Mass",
        "orbit_type": "Orbit Type",
        "power_requirement": "Power Requirement",
        "deployment_type": "Deployment Type",
        "launch_timeline": "Launch Timeline",
        "risk_tolerance": "Risk Tolerance",
    }

    for key, label in param_labels.items():
        value = mission_params.get(key, "Not specified")
        mission_section += f"- **{label}**: {value}\n"

    # Format retrieved context
    context_section = "\n## RETRIEVED NASA DOCUMENTATION\n"
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_section += f"\n### Source {i}: {chunk['source']} (Page {chunk['page']})\n"
        context_section += f"{chunk['text']}\n"

    # Build full prompt
    full_prompt = f"""{mission_section}
{context_section}

## INSTRUCTIONS
Based on the mission parameters above and the retrieved NASA documentation,
provide a comprehensive launch integration recommendation covering:

1. **Recommended Launch Type** — Dedicated vs Rideshare, with justification
2. **Deployment Strategy** — Method and approach for the given payload
3. **Risk Considerations** — Integration risks, timeline risks, and technical risks
4. **Licensing Requirements** — Regulatory and licensing needs
5. **Payload Compatibility Issues** — Any compatibility concerns or constraints

Format your response with clear headers and bullet points.
Ground every recommendation in the retrieved documentation."""

    logger.info(f"Built prompt with {len(retrieved_chunks)} context chunks and {len(mission_params)} parameters")
    return full_prompt


def get_system_prompt() -> str:
    """Return the system prompt for the LLM."""
    return SYSTEM_PROMPT


if __name__ == "__main__":
    sample_params = {
        "payload_mass": "50 kg",
        "orbit_type": "LEO (Sun-Synchronous)",
        "power_requirement": "100W",
        "deployment_type": "CubeSat Deployer",
        "launch_timeline": "Q3 2025",
        "risk_tolerance": "Medium",
    }
    sample_chunks = [
        {"text": "Sample NASA documentation text...", "source": "test.pdf", "page": 1},
    ]
    prompt = build_prompt(sample_params, sample_chunks)
    print(prompt)
