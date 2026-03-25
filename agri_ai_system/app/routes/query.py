import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_pipeline import RagPipelineService

router = APIRouter(prefix="/query", tags=["RAG Query"])
rag_service = RagPipelineService(base_path=Path(__file__).resolve().parents[2])


@router.post("", response_model=QueryResponse)
async def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
    try:
        return await asyncio.to_thread(
            rag_service.answer_query, payload.question, payload.top_k
        )
    except Exception as exc:  # pragma: no cover - runtime error surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc
