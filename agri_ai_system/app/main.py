import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

BASE_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = BASE_DIR / ".env"
ENV_EXAMPLE_FILE = BASE_DIR / ".env.example"

# Load environment variables before importing route modules.
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE)
elif ENV_EXAMPLE_FILE.exists():
    load_dotenv(dotenv_path=ENV_EXAMPLE_FILE)

from app.routes.analytics import router as analytics_router
from app.routes.query import hybrid_rag_service, router as query_router

app = FastAPI(
    title="AI-Powered Agriculture Intelligence System",
    version="1.0.0",
    description="RAG + analytics backend for agriculture decision intelligence",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "null",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    # Optional preload. Default is disabled to keep startup fast and reliable.
    if os.getenv("INDEX_ON_STARTUP", "false").lower() != "true":
        logging.getLogger(__name__).info("Skipping startup index build (INDEX_ON_STARTUP=false)")
        return

    try:
        # Warm up retrievers if startup indexing is explicitly enabled.
        hybrid_rag_service.vector_retriever.ensure_index()
        hybrid_rag_service.keyword_retriever.ensure_index()
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Knowledge base initialization skipped at startup: %s", exc
        )


@app.get("/")
def healthcheck() -> dict:
    return {
        "status": "ok",
        "service": "agri_ai_system",
        "docs": "/docs",
    }


app.include_router(query_router)
app.include_router(analytics_router)
