import logging
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

try:
    from langchain_ollama import ChatOllama
except ImportError:  # pragma: no cover - optional local backend
    ChatOllama = None

from app.models.schemas import QueryResponse, RetrievedSource
from app.services.data_loader import DataLoaderService
from app.services.embeddings import get_embeddings
from app.services.vector_store import VectorStoreService
from app.utils.text_processing import preprocess_documents

logger = logging.getLogger(__name__)


EXPERT_SYSTEM_PROMPT = (
    "You are an expert agriculture advisor.\n\n"
    "Your task is to answer the user's question using the available context.\n\n"
    "IMPORTANT:\n"
    "- Always provide a useful answer\n"
    "- Even if context is limited, infer logically\n"
    "- Do NOT say 'I cannot answer'\n"
    "- Do NOT ask for clarification\n"
    "- Combine available knowledge into a clear explanation\n"
    "- Keep it simple and practical\n\n"
    "Focus on giving the best possible helpful answer."
)

GENERAL_AGRI_KNOWLEDGE = "General agriculture knowledge about crops, soil, irrigation."


class TTLCache:
    def __init__(self, ttl_seconds: int = 600, max_items: int = 200) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._values: Dict[str, Tuple[float, QueryResponse]] = {}
        self._lock = Lock()

    def get(self, key: str) -> QueryResponse | None:
        with self._lock:
            value = self._values.get(key)
            if not value:
                return None
            expires_at, payload = value
            if expires_at < time.time():
                self._values.pop(key, None)
                return None
            return payload

    def set(self, key: str, value: QueryResponse) -> None:
        with self._lock:
            if len(self._values) >= self.max_items:
                oldest_key = sorted(self._values.items(), key=lambda item: item[1][0])[0][0]
                self._values.pop(oldest_key, None)
            self._values[key] = (time.time() + self.ttl_seconds, value)


class RagPipelineService:
    def __init__(self, base_path: Path) -> None:
        self.base_path = base_path
        self.data_loader = DataLoaderService(base_path / "data")
        self.embedding_model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embeddings = None
        self.vector_service = VectorStoreService(base_path / "vector_db")
        self.cache = TTLCache(
            ttl_seconds=int(os.getenv("QUERY_CACHE_TTL", "600")),
            max_items=int(os.getenv("QUERY_CACHE_MAX_ITEMS", "200")),
        )
        self._initialized = False

    def _ensure_embeddings(self):
        if self.embeddings is None:
            self.embeddings = get_embeddings(self.embedding_model_name)
        return self.embeddings

    def _get_llm(self):
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        model_name = os.getenv("LLM_MODEL", "gpt-4.1-nano")

        if provider == "openai":
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
            api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
            kwargs = {
                "model": model_name,
                "temperature": 0.1,
            }
            if base_url:
                kwargs["base_url"] = base_url
            if api_key:
                kwargs["api_key"] = api_key
            return ChatOpenAI(**kwargs)

        if provider == "ollama" and ChatOllama is not None:
            return ChatOllama(model=model_name, temperature=0.1)

        return None

    def initialize_knowledge_base(self, force_rebuild: bool = False) -> None:
        if self._initialized and not force_rebuild:
            return

        embeddings = self._ensure_embeddings()

        if force_rebuild:
            logger.info("Force rebuild requested for vector store collection")
            self.vector_service.reset_collection(embeddings)

        if not self.vector_service.has_documents(embeddings):
            logger.info("Building vector index from data sources")
            docs = self.data_loader.load_all_documents()
            chunks = preprocess_documents(docs, chunk_size=500, chunk_overlap=50)
            store = self.vector_service.get_store(embeddings)
            batch_size = int(os.getenv("INDEX_BATCH_SIZE", "128"))
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                store.add_documents(batch)
            logger.info("Vector index built with %s chunks", len(chunks))
        else:
            logger.info("Existing vector index found, skipping rebuild")

        self._initialized = True

    def _retrieve(self, question: str, top_k: int) -> List[Tuple[Document, float]]:
        try:
            store = self.vector_service.get_store(self._ensure_embeddings())
            return store.similarity_search_with_relevance_scores(question, k=top_k)
        except Exception as exc:
            raise RuntimeError(
                "Retrieval failed. Check EMBEDDING_BACKEND and Hugging Face token configuration "
                "(HUGGINGFACEHUB_API_TOKEN), then restart backend. "
                f"Original error: {exc!r}"
            ) from exc

    def _build_prompt(self, question: str, context: str) -> List[Any]:
        user = (
            "Question:\n"
            f"{question}\n\n"
            "Context:\n"
            f"{context}\n\n"
            "Provide a practical and clear agriculture answer."
        )
        return [SystemMessage(content=EXPERT_SYSTEM_PROMPT), HumanMessage(content=user)]

    def _fallback_answer(self, question: str, docs: List[Tuple[Document, float]]) -> str:
        if not docs:
            return (
                f"For '{question}', use practical agriculture fundamentals: maintain healthy soil structure, "
                "apply crop-appropriate irrigation, manage nutrients based on crop stage, and monitor pests "
                "and weather regularly for timely decisions."
            )

        snippets = [d.page_content[:280] for d, _ in docs[:3]]
        return (
            f"Based on available agriculture records for '{question}', here is practical guidance: "
            + " ".join(snippets)
        )

    def answer_query(self, question: str, top_k: int = 4) -> QueryResponse:
        cache_key = f"{question.strip().lower()}::{top_k}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.initialize_knowledge_base()
        effective_top_k = min(5, max(3, top_k))
        retrieved = self._retrieve(question, effective_top_k)

        context = "\n\n".join([doc.page_content for doc, _ in retrieved[:5]])
        if not context:
            context = GENERAL_AGRI_KNOWLEDGE
        llm = self._get_llm()

        if llm is None:
            answer = self._fallback_answer(question, retrieved)
        else:
            try:
                prompt_messages = self._build_prompt(question, context)
                chain = llm | StrOutputParser()
                answer = chain.invoke(prompt_messages)
            except Exception as exc:
                logger.warning("LLM call failed, falling back to extractive answer: %s", exc)
                answer = self._fallback_answer(question, retrieved)

        confidence = 0.0
        if retrieved:
            confidence = max(0.0, min(1.0, sum(score for _, score in retrieved) / len(retrieved)))

        sources: List[RetrievedSource] = []
        reasoning: List[str] = []
        for idx, (doc, score) in enumerate(retrieved):
            preview = doc.page_content[:180].replace("\n", " ")
            sources.append(
                RetrievedSource(
                    source=str(doc.metadata.get("source", "unknown")),
                    chunk_id=str(doc.metadata.get("row_index", idx)),
                    score=round(score, 4),
                    preview=preview,
                )
            )
            if idx < 3:
                reasoning.append(
                    f"Retrieved source {idx + 1} has relevance {round(score, 3)} and mentions: {preview}"
                )

        response = QueryResponse(
            answer=answer,
            confidence=round(confidence, 4),
            strategy_used="vector",
            reasoning=reasoning,
            sources=sources,
            metadata={
                "top_k": top_k,
                "retrieved_chunks": len(retrieved),
                "llm_provider": os.getenv("LLM_PROVIDER", "openai"),
                "llm_model": os.getenv("LLM_MODEL", "gpt-4.1-nano"),
            },
        )
        self.cache.set(cache_key, response)
        return response
