from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural language agriculture query")
    top_k: int = Field(4, ge=1, le=10, description="How many chunks to retrieve")


class RetrievedSource(BaseModel):
    source: str
    chunk_id: Optional[str] = None
    score: float = 0.0
    preview: str


class QueryResponse(BaseModel):
    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: List[str]
    sources: List[RetrievedSource]
    metadata: Dict[str, Any]


class CropInsightsResponse(BaseModel):
    best_crops_by_soil: List[Dict[str, Any]]
    seasonal_patterns: List[Dict[str, Any]]
    irrigation_impact: List[Dict[str, Any]]
    dataset_overview: Dict[str, Any]
