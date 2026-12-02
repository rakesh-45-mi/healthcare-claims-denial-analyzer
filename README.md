# Healthcare Claims & Denial Analyzer (RAG + SQL + LLM)

An end-to-end Healthcare Revenue Cycle & Denials Intelligence application built with **Python, FastAPI, Streamlit, ChromaDB, SQLite, and Gemini / OpenAI APIs**.

Given a denied medical insurance claim, the system:
1. **Queries SQLite** for historical payer, CPT, and CARC denial patterns (denial rates, average days to submit, appeal overturn rates, and similar past claims).
2. **Retrieves Payer Policy Rules via RAG** from ingested healthcare payer policy PDFs stored in **ChromaDB** (with an automatic local TF-IDF cosine-similarity fallback).
3. **Generates a Root-Cause Analysis & Automated Appeal Letter** grounded in both the SQL trends and exact policy citations using **Google Gemini** or **OpenAI** (plus a zero-key Offline Policy-Grounded mode so you can run and test immediately).

---

## Project Architecture

```text
healthcare-claims-denial-analyzer/
├── app/
│   ├── api.py               # FastAPI REST API (/health, /claims, /analytics, /analyze-denial, /policies)
│   ├── config.py            # Environment settings & paths
│   ├── database.py          # SQLite queries & historical denial pattern analytics
│   ├── llm_analyzer.py      # Gemini / OpenAI / Offline root-cause & appeal generator
│   ├── rag_pipeline.py      # PDF chunking + ChromaDB vector store (with TF-IDF fallback)
│   ├── schemas.py           # Pydantic v2 request/response schemas
│   └── streamlit_app.py     # Multi-tab Streamlit dashboard, analyzer & policy explorer
├── data/
│   ├── claims.csv           # 250 synthetic medical insurance claims (CSV)
│   ├── claims.json          # 250 synthetic medical insurance claims (JSON)
│   ├── claims.db            # Pre-populated SQLite claims database
│   └── policies/            # 4 realistic synthetic payer policy PDFs (UHC, BCBS, Aetna, Cigna)
├── scripts/
│   ├── generate_claims.py   # Regenerate synthetic claims CSV, JSON & SQLite DB
│   └── generate_policies.py # Regenerate the 4 sample payer policy PDFs
├── tests/
│   └── test_analyzer.py     # End-to-end pytest suite (SQLite, RAG, Analyzer, FastAPI)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/rakesh-45-mi/healthcare-claims-denial-analyzer.git
cd healthcare-claims-denial-analyzer

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys (Optional)
Copy `.env.example` to `.env` and add either a **Gemini API key** or **OpenAI API key**:
```bash
cp .env.example .env
```
> **Note:** If you leave both keys blank, the app automatically runs in **Offline Policy-Grounded Mode**, so you can demo the full SQL + RAG + Appeal workflow immediately.

### 3. (Optional) Regenerate Synthetic Data & Policy PDFs
The repository comes pre-populated with 250 claims (`data/claims.db`, `claims.csv`, `claims.json`) and 4 payer policy PDFs in `data/policies/`. To regenerate them:
```bash
python scripts/generate_claims.py
python scripts/generate_policies.py
```

### 4. Run the FastAPI Backend
```bash
uvicorn app.api:app --reload --port 8000
```
Interactive Swagger API docs are available at `http://127.0.0.1:8000/docs`.

### 5. Run the Streamlit UI
Open a second terminal (with the virtual environment activated):
```bash
streamlit run app/streamlit_app.py
```
In the Streamlit sidebar, you can toggle between **Direct Python Engine** (standalone) and **FastAPI Backend** (`http://127.0.0.1:8000`).

---

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and active vector store backend |
| `GET` | `/claims` | List claims (filter by `status`, `payer`, `denial_code`, `limit`) |
| `GET` | `/claims/{claim_id}` | Fetch a single claim record |
| `GET` | `/analytics` | Dashboard KPIs and breakdowns by Payer, CARC code, and CPT |
| `GET` | `/policies` | List available payer policy PDFs |
| `POST` | `/ingest-policies` | Chunk and index all PDFs in `data/policies/` into ChromaDB |
| `GET` | `/policies/search?q=...` | Semantic search over ingested policy PDFs |
| `POST` | `/analyze-denial` | Run SQL pattern analysis + RAG retrieval + LLM root-cause & appeal drafting |

---

## Running Tests
```bash
pytest -v
```
