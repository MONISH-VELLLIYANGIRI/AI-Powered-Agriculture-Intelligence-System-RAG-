from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.data_loader import DataLoaderService
from app.utils.text_processing import preprocess_documents


class KeywordRetriever:
    """TF-IDF keyword retriever for lexical/agronomic term matching."""

    def __init__(self, base_path: Path) -> None:
        self.data_loader = DataLoaderService(base_path / "data")
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
        )
        self.documents: List[Document] = []
        self.doc_matrix = None
        self._indexed = False

    def ensure_index(self) -> None:
        if self._indexed:
            return

        docs = self.data_loader.load_all_documents()
        chunks = preprocess_documents(docs, chunk_size=500, chunk_overlap=50)
        texts = [doc.page_content for doc in chunks]

        if texts:
            self.doc_matrix = self.vectorizer.fit_transform(texts)
            self.documents = chunks

        self._indexed = True

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Document, float]]:
        self.ensure_index()

        if self.doc_matrix is None or not self.documents:
            return []

        query_vec = self.vectorizer.transform([query])
        similarity_scores = cosine_similarity(query_vec, self.doc_matrix).flatten()

        ranked_indices = similarity_scores.argsort()[::-1][:top_k]
        results: List[Tuple[Document, float]] = []
        for idx in ranked_indices:
            score = float(similarity_scores[idx])
            if score <= 0:
                continue

            doc = self.documents[int(idx)]
            enriched_doc = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "retriever": "keyword"},
            )
            results.append((enriched_doc, score))

        return results
