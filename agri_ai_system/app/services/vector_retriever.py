import os
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document

from app.services.data_loader import DataLoaderService
from app.services.embeddings import get_embeddings
from app.services.vector_store import VectorStoreService
from app.utils.text_processing import preprocess_documents


class VectorRetriever:
    """Semantic retriever backed by Chroma similarity search."""

    def __init__(self, base_path: Path) -> None:
        self.data_loader = DataLoaderService(base_path / "data")
        self.embedding_model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embeddings = None
        self.vector_service = VectorStoreService(base_path / "vector_db")
        self._initialized = False

    def _ensure_embeddings(self):
        if self.embeddings is None:
            self.embeddings = get_embeddings(self.embedding_model_name)
        return self.embeddings

    def ensure_index(self) -> None:
        if self._initialized:
            return

        embeddings = self._ensure_embeddings()
        if not self.vector_service.has_documents(embeddings):
            docs = self.data_loader.load_all_documents()
            chunks = preprocess_documents(docs, chunk_size=500, chunk_overlap=50)
            store = self.vector_service.get_store(embeddings)
            batch_size = int(os.getenv("INDEX_BATCH_SIZE", "128"))
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                store.add_documents(batch)

        self._initialized = True

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Document, float]]:
        self.ensure_index()
        store = self.vector_service.get_store(self._ensure_embeddings())
        results = store.similarity_search_with_relevance_scores(query, k=top_k)

        enriched: List[Tuple[Document, float]] = []
        for doc, score in results:
            enriched_doc = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "retriever": "vector"},
            )
            enriched.append((enriched_doc, float(score)))
        return enriched
