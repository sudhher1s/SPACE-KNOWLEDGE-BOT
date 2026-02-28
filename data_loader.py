"""
Layer 1 — Document Loading
Extracts text from all PDFs in the data collection directory using PyMuPDF.
"""

import os
import logging
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "one_data collection")


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """
    Load all PDF files from the specified directory.

    Returns:
        List of dicts with keys: 'text', 'source', 'page'
    """
    documents = []

    if not os.path.isdir(data_dir):
        logger.error(f"Data directory not found: {data_dir}")
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        logger.warning(f"No PDF files found in {data_dir}")
        return documents

    logger.info(f"Found {len(pdf_files)} PDF file(s) in {data_dir}")

    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(data_dir, pdf_file)
        try:
            doc = fitz.open(pdf_path)
            logger.info(f"Processing: {pdf_file} ({len(doc)} pages)")

            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text").strip()

                if text:
                    documents.append({
                        "text": text,
                        "source": pdf_file,
                        "page": page_num + 1,
                    })

            doc.close()
            logger.info(f"Successfully loaded {pdf_file}")

        except Exception as e:
            logger.error(f"Error processing {pdf_file}: {e}")
            continue

    logger.info(f"Total documents loaded: {len(documents)} pages from {len(pdf_files)} files")
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    docs = load_documents()
    for d in docs[:3]:
        print(f"\n--- {d['source']} | Page {d['page']} ---")
        print(d["text"][:300])
