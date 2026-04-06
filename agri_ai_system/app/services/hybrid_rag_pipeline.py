import asyncio
import logging
import os
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

try:
    from langchain_ollama import ChatOllama
except ImportError:  # pragma: no cover - optional local backend
    ChatOllama = None

from app.models.schemas import QueryResponse
from app.services.fusion import fuse_results
from app.services.keyword_retriever import KeywordRetriever
from app.services.query_analyzer import QueryAnalyzer
from app.services.response_cleaner import clean_context_chunks, clean_text, remove_repeated_sentences
from app.services.vector_retriever import VectorRetriever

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


def extract_response(text: str) -> str:
    if not text:
        return ""

    marker = "response:"
    lowered = text.lower()
    if marker in lowered:
        index = lowered.rfind(marker)
        return text[index + len(marker) :].strip()
    return text.strip()


def clean_context(texts: List[str]) -> List[str]:
    cleaned: List[str] = []

    for t in texts:
        if not t:
            continue
        t = extract_response(t)
        t = re.sub(r"instruction:\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"input:\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            cleaned.append(t)

    deduplicated: List[str] = []
    seen: set[str] = set()
    for text in cleaned:
        normalized = text.lower()
        if normalized not in seen:
            seen.add(normalized)
            deduplicated.append(text)

    return deduplicated


class TTLCache:
    def __init__(self, ttl_seconds: int = 600, max_items: int = 200) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._values: Dict[str, tuple[float, QueryResponse]] = {}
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


class HybridRagPipelineService:
    """Adaptive hybrid RAG orchestrator for vector, keyword, and direct LLM strategies."""

    def __init__(self, base_path: Path) -> None:
        self.base_path = base_path
        self.query_analyzer = QueryAnalyzer()
        self.vector_retriever = VectorRetriever(base_path)
        self.keyword_retriever = KeywordRetriever(base_path)
        self.cache = TTLCache(
            ttl_seconds=int(os.getenv("QUERY_CACHE_TTL", "600")),
            max_items=int(os.getenv("QUERY_CACHE_MAX_ITEMS", "200")),
        )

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

    def _build_context_prompt(self, question: str, context: str) -> List[Any]:
        user = (
            f"Question: {question}\n\n"
            f"Knowledge:\n"
            f"{context}\n\n"
            "Provide a practical and clear agriculture answer."
        )
        return [SystemMessage(content=EXPERT_SYSTEM_PROMPT), HumanMessage(content=user)]

    def _heuristic_answer(self, question: str, source_snippets: List[str]) -> str:
        if source_snippets:
            combined = " ".join(source_snippets[:3])
            clean = clean_context_chunks([combined], max_length=360)
            if clean:
                return (
                    f"For '{question}', here is practical guidance based on the available agriculture information: "
                    f"{clean}"
                )

        return (
            f"For '{question}', use a practical agriculture approach: maintain balanced soil nutrients, "
            "ensure crop-appropriate irrigation, monitor pest and disease pressure regularly, and adjust "
            "field practices based on crop growth stage and local weather."
        )

    def _finalize_answer(self, answer: str) -> str:
        text = clean_text(answer)
        text = remove_repeated_sentences(text)
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            text = (
                "Use balanced soil management, suitable irrigation scheduling, and regular crop monitoring "
                "to improve productivity and reduce avoidable losses."
            )

        if len(text) > 500:
            cut = text[:500]
            last_stop = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
            text = cut[: last_stop + 1].strip() if last_stop > 50 else cut.rstrip() + "."

        blocked_phrases = [
            "i cannot answer",
            "i can't answer",
            "could not",
            "insufficient information",
            "not enough context",
        ]
        lowered = text.lower()
        if any(phrase in lowered for phrase in blocked_phrases):
            text = (
                "Based on available agriculture guidance, focus on soil health, timely irrigation, crop-specific "
                "nutrient management, and regular field observation to improve yield outcomes."
            )

        if text and text[-1] not in ".!?":
            text += "."

        return text

    def _invoke_llm(self, messages: List[Any], fallback_answer: str) -> str:
        llm = self._get_llm()
        if llm is None:
            return fallback_answer

        try:
            chain = llm | StrOutputParser()
            return chain.invoke(messages)
        except Exception as exc:
            logger.warning("LLM call failed, using fallback answer: %s", exc)
            return fallback_answer

    def answer_query(self, question: str, top_k: int = 4) -> QueryResponse:
        cache_key = f"{question.strip().lower()}::{top_k}::hybrid"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        effective_top_k = min(5, max(3, top_k))

        analysis = self.query_analyzer.analyze(question)
        strategy_used = "vector"

        vector_results = []
        keyword_results = []
        fused_results = []

        if analysis.query_type == "general":
            strategy_used = "llm"
        elif analysis.query_type == "analytical":
            strategy_used = "hybrid"
            vector_results = self.vector_retriever.retrieve(question, top_k=effective_top_k)
            keyword_results = self.keyword_retriever.retrieve(question, top_k=effective_top_k)
            fused_results = fuse_results(vector_results, keyword_results, top_k=effective_top_k)
        else:
            strategy_used = "vector"
            vector_results = self.vector_retriever.retrieve(question, top_k=effective_top_k)
            fused_results = fuse_results(vector_results, [], top_k=effective_top_k)

        context_chunks: List[str] = []
        fused_scores: List[float] = []

        for fused in fused_results:
            doc = fused.document
            context_chunks.append(doc.page_content)
            fused_scores.append(float(fused.score))

        # Extract response-only chunks and keep top 3-5 snippets for synthesis.
        cleaned_context_chunks = clean_context(context_chunks)
        selected_chunks = cleaned_context_chunks[:5]
        context = "\n".join(selected_chunks)
        if not context:
            context = GENERAL_AGRI_KNOWLEDGE

        fallback = self._heuristic_answer(question, selected_chunks)
        answer = self._invoke_llm(self._build_context_prompt(question, context), fallback)

        # Post-process the answer for clean, readable output
        answer = self._finalize_answer(answer)

        if fused_scores:
            confidence = max(0.0, min(1.0, sum(fused_scores) / len(fused_scores)))
        elif vector_results:
            vector_avg = sum(float(score) for _, score in vector_results) / len(vector_results)
            confidence = max(0.0, min(1.0, vector_avg))
        else:
            confidence = 0.35
        confidence = round(confidence, 4)

        response = QueryResponse(
            answer=answer,
            confidence=confidence,
        )
        self.cache.set(cache_key, response)
        return response

    async def answer_query_async(self, question: str, top_k: int = 4) -> QueryResponse:
        return await asyncio.to_thread(self.answer_query, question, top_k)
