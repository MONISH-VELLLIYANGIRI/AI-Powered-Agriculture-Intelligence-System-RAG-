from dataclasses import dataclass


@dataclass
class QueryAnalysis:
    query_type: str
    rationale: str


class QueryAnalyzer:
    """Rule-based intent classifier for adaptive retrieval strategy selection."""

    ANALYTICAL_KEYWORDS = {
        "impact",
        "affect",
        "effect",
        "compare",
        "analysis",
        "trend",
        "correlation",
        "why",
        "how does",
        "influence",
        "yield",
    }

    FACTUAL_KEYWORDS = {
        "best",
        "suitable",
        "recommend",
        "which crop",
        "ideal",
        "for soil",
        "for season",
        "method",
        "tips",
    }

    GENERAL_PATTERNS = (
        "what is",
        "define",
        "explain",
        "overview",
        "introduction",
    )

    def analyze(self, query: str) -> QueryAnalysis:
        q = query.strip().lower()

        if any(q.startswith(pattern) for pattern in self.GENERAL_PATTERNS):
            return QueryAnalysis(
                query_type="general",
                rationale="General definitional pattern detected.",
            )

        if any(keyword in q for keyword in self.ANALYTICAL_KEYWORDS):
            return QueryAnalysis(
                query_type="analytical",
                rationale="Analytical keyword detected; combine retrieval methods.",
            )

        if any(keyword in q for keyword in self.FACTUAL_KEYWORDS):
            return QueryAnalysis(
                query_type="factual",
                rationale="Factual recommendation keyword detected.",
            )

        # Conservative default for agriculture decision queries.
        return QueryAnalysis(
            query_type="factual",
            rationale="Defaulting to factual strategy for practical query handling.",
        )
