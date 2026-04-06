from typing import List


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def compute_confidence(
    strategy_used: str,
    vector_scores: List[float],
    keyword_scores: List[float],
    fused_scores: List[float],
) -> float:
    """Estimate confidence from retrieval quality and selected strategy."""
    if strategy_used == "llm":
        # Direct LLM answers are less grounded by default.
        return 0.45

    if not fused_scores:
        return 0.2

    fused_avg = sum(fused_scores) / max(1, len(fused_scores))
    vector_avg = sum(vector_scores) / len(vector_scores) if vector_scores else 0.0
    keyword_avg = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0.0

    if strategy_used == "vector":
        return round(_clamp(0.3 + (0.7 * vector_avg)), 4)

    if strategy_used in {"keyword", "hybrid"}:
        blended = 0.5 * vector_avg + 0.3 * keyword_avg + 0.2 * fused_avg
        return round(_clamp(0.25 + (0.75 * blended)), 4)

    return round(_clamp(0.2 + (0.8 * fused_avg)), 4)
