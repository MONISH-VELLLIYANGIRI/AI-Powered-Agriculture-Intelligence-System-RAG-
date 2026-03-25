# AI-Powered Agriculture Intelligence System

Full-stack agriculture intelligence app with a FastAPI backend (RAG + analytics) and a lightweight HTML/CSS/JS frontend.

## Features

- Natural language agriculture Q&A with Retrieval Augmented Generation (RAG)
- ChromaDB vector store with HuggingFace embeddings
- Configurable LLM provider (`openai` or `ollama`)
- Confidence score, source chunks, and reasoning traces
- Dataset insights endpoint for crop, season, and irrigation analysis
- Query result caching and structured logging
- Responsive frontend dashboard for query + analytics

## Project Structure

```text
agri_ai_system/
├── app/
│   ├── main.py
│   ├── routes/
│   │   ├── query.py
│   │   └── analytics.py
│   ├── services/
│   │   ├── rag_pipeline.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   └── data_loader.py
│   ├── models/
│   │   └── schemas.py
│   └── utils/
│       └── text_processing.py
├── data/
│   ├── agriculture_dataset.csv
│   └── documents/
├── vector_db/
├── index.html
├── styles.css
├── script.js
├── requirements.txt
└── README.md
```

## Setup

Recommended Python: 3.11 or 3.12 (3.14 may show compatibility warnings from some LangChain internals).

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

If C drive is low on storage, create the venv on D drive:

```bash
python -m venv D:\agri_ai_venv
D:\agri_ai_venv\Scripts\activate
set TMP=D:\temp
set TEMP=D:\temp
set PIP_CACHE_DIR=D:\pip-cache
pip install --prefer-binary -r requirements.txt
```

3. Copy environment template:

```bash
copy .env.example .env
```

4. Set values in `.env`:
- `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`, or
- `LLM_PROVIDER=ollama` with a local model available.
- `EMBEDDING_BACKEND=inference_api` and `HUGGINGFACEHUB_API_TOKEN=...`.

Embedding backends:
- `inference_api` (default): no heavy local ML install required.
- `local`: uses local sentence-transformers via `langchain-huggingface`.

## Run Backend

```bash
uvicorn app.main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

Backend notes:
- The app auto-loads environment variables from `.env`.
- CORS is enabled for local frontend origins (`127.0.0.1:5500`, `localhost:5500`, `127.0.0.1:3000`, `localhost:3000`).

## Run Frontend

Option 1 (simple): open `index.html` directly in your browser.

Option 2 (recommended): run a local static server from this folder:

```bash
python -m http.server 5500
```

Then open `http://127.0.0.1:5500`.

The frontend is already configured to call the backend at `http://127.0.0.1:8000`.

Connection checklist:
- Backend must be running at `http://127.0.0.1:8000`.
- Frontend should be opened from `http://127.0.0.1:5500` (recommended) or `http://localhost:5500`.
- For `POST /query`, set valid embedding credentials in `.env` (for default mode: `HUGGINGFACEHUB_API_TOKEN`).

## API Endpoints

### `POST /query`

Request:

```json
{
  "question": "Which crops are suitable for sandy soil?",
  "top_k": 4
}
```

Response includes:
- `answer`
- `confidence`
- `reasoning`
- `sources`
- `metadata`

### `GET /analytics/crop-insights`

Returns:
- `best_crops_by_soil`
- `seasonal_patterns`
- `irrigation_impact`
- `dataset_overview`

## Frontend Overview

- `index.html`: dashboard layout and UI sections
- `styles.css`: responsive green-themed card design
- `script.js`: API calls, loading states, error handling, and dynamic DOM rendering

## Data Ingestion

- The service loads the dataset directly from HuggingFace using:
  `load_dataset("Mahesh2841/Agriculture")`.
- You can configure dataset source with:
  `HF_DATASET_ID` and `HF_DATASET_SPLIT` in `.env`.
- If HuggingFace is unreachable, it falls back to `data/agriculture_dataset.csv` when present.
- Place `.pdf`, `.txt`, `.md`, or `.csv` files in `data/documents/` to enrich retrieval context.

## Notes

- RAG index is initialized on startup and persisted in `vector_db/`.
- Query responses are cached in memory with configurable TTL.
- The assistant is prompt-constrained to answer from retrieved context and avoid hallucination.
