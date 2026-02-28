"""
Layer 8 — LLM Configuration
Configures Gemini 2.5 Flash via google-generativeai SDK.
"""

import os
import logging
from dotenv import load_dotenv
import google.generativeai as genai

logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

MODEL_NAME = "gemini-2.5-flash"


def configure_llm() -> genai.GenerativeModel:
    """
    Configure and return a Gemini generative model instance.

    Returns:
        Configured GenerativeModel instance.

    Raises:
        ValueError: If GEMINI_API_KEY is not set.
    """
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        logger.error("GEMINI_API_KEY not found in environment variables")
        raise ValueError(
            "GEMINI_API_KEY is not set. "
            "Please set it in your .env file or as an environment variable."
        )

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=genai.GenerationConfig(
            temperature=0.3,
            top_p=0.95,
            max_output_tokens=4096,
        ),
    )

    logger.info(f"Gemini model '{MODEL_NAME}' configured successfully")
    return model


def generate_response(model: genai.GenerativeModel, system_prompt: str, user_prompt: str) -> str:
    """
    Generate a response from the Gemini model.

    Args:
        model: Configured GenerativeModel instance.
        system_prompt: The system-level instruction prompt.
        user_prompt: The user's formatted query with context.

    Returns:
        Generated text response.
    """
    try:
        response = model.generate_content(
            [
                {"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]},
            ]
        )

        if response and response.text:
            logger.info(f"Generated response ({len(response.text)} chars)")
            return response.text
        else:
            logger.warning("Empty response received from Gemini")
            return "No response generated. Please try again."

    except Exception as e:
        logger.error(f"Error generating response: {e}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    model = configure_llm()
    response = generate_response(
        model,
        "You are a helpful assistant.",
        "What is a CubeSat?",
    )
    print(response)
