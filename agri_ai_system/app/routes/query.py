from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse
from app.services.hybrid_rag_pipeline import HybridRagPipelineService

router = APIRouter(prefix="/query", tags=["RAG Query"])
hybrid_rag_service = HybridRagPipelineService(base_path=Path(__file__).resolve().parents[2])


@router.post("", response_model=QueryResponse)
async def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
    try:
        return await hybrid_rag_service.answer_query_async(
            payload.question, payload.top_k
        )
    except Exception as exc:  # pragma: no cover - runtime error surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc
