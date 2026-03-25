from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


class VectorStoreService:
    def __init__(self, persist_directory: Path, collection_name: str = "agri_knowledge") -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)

    def get_store(self, embeddings: Embeddings) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=embeddings,
            persist_directory=str(self.persist_directory),
        )

    def has_documents(self, embeddings: Embeddings) -> bool:
        store = self.get_store(embeddings)
        result = store.get(limit=1)
        ids = result.get("ids", []) if result else []
        return len(ids) > 0

    def reset_collection(self, embeddings: Embeddings) -> None:
        store = self.get_store(embeddings)
        store.delete_collection()
        # Re-create lazily on next call.
        self.get_store(embeddings)
