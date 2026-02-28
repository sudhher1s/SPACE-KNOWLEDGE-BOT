# 🚀 AI Launch Integration Advisor for Small Satellite Missions

A RAG-based Decision Intelligence System that helps mission planners make informed decisions about small satellite launch integration using NASA Launch Services documentation.

## 🎯 What It Does

Given your mission parameters, the system:
- Retrieves relevant information from NASA technical documentation
- Uses Gemini 2.5 Flash to generate expert recommendations on:
  - **Launch Type** — Dedicated vs Rideshare
  - **Deployment Strategy** — Method and approach
  - **Risk Considerations** — Integration and timeline risks
  - **Licensing Requirements** — Regulatory needs
  - **Payload Compatibility** — Constraints and concerns

## 🏗️ Architecture

10-layer RAG pipeline:

```
PDFs → Load → Chunk → Embed → Store (ChromaDB)
                                      ↓
User Query → Retrieve → Build Prompt → Gemini 2.5 Flash → Recommendation
```

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file (or copy `.env.example`):

```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Ingest NASA Documents

```bash
python ingest.py
```

This loads all PDFs from `./one_data collection/`, splits them into chunks, generates embeddings, and stores them in ChromaDB.

### 4. Run the Advisor

```bash
python main.py
```

You'll be prompted to enter:
1. Payload Mass
2. Orbit Type
3. Power Requirement
4. Deployment Type
5. Launch Timeline
6. Risk Tolerance

The system will retrieve relevant NASA documentation and generate a tailored launch integration recommendation.

## 📚 NASA Source Documents

| Document | Description |
|----------|-------------|
| launch-services-program-fact-sheet.pdf | LSP program overview |
| lsp_brochure_508.pdf | Launch Services Program brochure |
| TOR-2014-02199.pdf | Technical Operating Report |
| 10-soa-integration-launch-deployment-2024.pdf | State of the Art: Integration, Launch & Deployment |

## 🛠️ Tech Stack

- **Document Processing**: PyMuPDF
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Store**: ChromaDB (persistent)
- **LLM**: Google Gemini 2.5 Flash
- **Language**: Python 3.10+

## 📁 Project Structure

See [project_structure.md](./project_structure.md) for the full directory layout and layer descriptions.
