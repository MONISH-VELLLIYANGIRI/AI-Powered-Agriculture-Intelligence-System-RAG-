import re
from typing import Iterable, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and remove simple non-informative noise."""
    cleaned = re.sub(r"\s+", " ", text)
    cleaned = re.sub(r"[^\x20-\x7E\n\r\t]", "", cleaned)
    return cleaned.strip()


def chunk_documents(
    documents: Iterable[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> List[Document]:
    """Chunk documents into approximately token-sized windows using a conservative fallback."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * 4,
        chunk_overlap=chunk_overlap * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(documents))


def preprocess_documents(
    documents: Iterable[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> List[Document]:
    cleaned_docs = []
    for doc in documents:
        cleaned_docs.append(
            Document(
                page_content=clean_text(doc.page_content),
                metadata=doc.metadata,
            )
        )
    return chunk_documents(cleaned_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
