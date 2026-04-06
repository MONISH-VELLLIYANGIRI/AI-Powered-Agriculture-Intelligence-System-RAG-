from dataclasses import dataclass
from typing import Dict, List, Tuple

from langchain_core.documents import Document


@dataclass
class FusedResult:
    document: Document
    score: float
    channels: List[str]


def _doc_key(doc: Document) -> str:
    source = str(doc.metadata.get("source", "unknown"))
    chunk_id = str(doc.metadata.get("row_index", doc.metadata.get("chunk_id", "na")))
    fingerprint = doc.page_content[:160]
    return f"{source}::{chunk_id}::{fingerprint}"


def fuse_results(
    vector_results: List[Tuple[Document, float]],
    keyword_results: List[Tuple[Document, float]],
    top_k: int,
    vector_weight: float = 0.65,
    keyword_weight: float = 0.35,
) -> List[FusedResult]:
    """Fuse and deduplicate semantic + lexical retrieval results."""
    aggregated: Dict[str, FusedResult] = {}

    for doc, score in vector_results:
        key = _doc_key(doc)
        weighted_score = max(0.0, score) * vector_weight
        aggregated[key] = FusedResult(document=doc, score=weighted_score, channels=["vector"])

    for doc, score in keyword_results:
        key = _doc_key(doc)
        weighted_score = max(0.0, score) * keyword_weight
        if key in aggregated:
            current = aggregated[key]
            current.score += weighted_score
            if "keyword" not in current.channels:
                current.channels.append("keyword")
        else:
            aggregated[key] = FusedResult(document=doc, score=weighted_score, channels=["keyword"])

    ranked = sorted(aggregated.values(), key=lambda item: item.score, reverse=True)
    return ranked[:top_k]
