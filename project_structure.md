# 📁 Project Structure — AI Launch Integration Advisor

```
AIGNITE 3.0/
│
├── one_data collection/             # NASA PDF source documents
│   ├── launch-services-program-fact-sheet.pdf
│   ├── lsp_brochure_508.pdf
│   ├── TOR-2014-02199.pdf
│   └── 10-soa-integration-launch-deployment-2024.pdf
│
├── vector_store/                    # ChromaDB persistent storage (auto-generated)
│
├── data_loader.py                   # Layer 1 — Document Loading (PyMuPDF)
├── text_chunker.py                  # Layer 2 — Text Chunking (800/200)
├── embedder.py                      # Layer 3 — Embeddings (all-MiniLM-L6-v2)
├── vector_store.py                  # Layer 4 — Vector Database (ChromaDB)
├── ingest.py                        # Layer 5 — Knowledge Base Builder
├── retriever.py                     # Layer 6 — Top-K Retrieval
├── prompt_builder.py                # Layer 7 — Prompt Engineering
├── llm_config.py                    # Layer 8 — Gemini 2.5 Flash Config
├── rag_pipeline.py                  # Layer 9 — RAG Pipeline
├── main.py                          # Layer 10 — CLI Interface
│
├── requirements.txt                 # Python dependencies
├── .env                             # API key (not committed)
├── .env.example                     # API key template
├── project_structure.md             # This file
├── README.md                        # Setup and usage guide
└── ingestion.log                    # Ingestion log (auto-generated)
```

## Layer Architecture

| Layer | File              | Purpose                                        |
|-------|-------------------|-------------------------------------------------|
| 1     | data_loader.py    | Extract text from NASA PDFs using PyMuPDF       |
| 2     | text_chunker.py   | Split text into 800-char chunks with 200 overlap |
| 3     | embedder.py       | Generate embeddings with all-MiniLM-L6-v2       |
| 4     | vector_store.py   | ChromaDB persistent vector storage              |
| 5     | ingest.py         | Orchestrate load → chunk → embed → store        |
| 6     | retriever.py      | Top-K semantic retrieval from ChromaDB          |
| 7     | prompt_builder.py | NASA Expert system prompt + context formatting  |
| 8     | llm_config.py     | Gemini 2.5 Flash API configuration              |
| 9     | rag_pipeline.py   | End-to-end retriever + prompt + LLM pipeline    |
| 10    | main.py           | Interactive CLI for mission planners            |
