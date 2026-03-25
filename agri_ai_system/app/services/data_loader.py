from pathlib import Path
import os
from typing import List

import pandas as pd
from datasets import load_dataset
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


class DataLoaderService:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.docs_dir = data_dir / "documents"
        self.dataset_csv = data_dir / "agriculture_dataset.csv"
        self.dataset_id = os.getenv("HF_DATASET_ID", "Mahesh2841/Agriculture")
        self.dataset_split = os.getenv("HF_DATASET_SPLIT", "train")
        self.docs_dir.mkdir(parents=True, exist_ok=True)

    def ensure_dataset_csv(self) -> Path:
        """Persist the HuggingFace dataset locally for debugging/inspection."""
        df = self.load_dataset_dataframe()
        df.to_csv(self.dataset_csv, index=False)
        return self.dataset_csv

    def load_dataset_dataframe(self) -> pd.DataFrame:
        """Load dataset from HuggingFace first, then fallback to local CSV if needed."""
        max_rows = int(os.getenv("DATASET_MAX_ROWS", "800"))

        try:
            ds = load_dataset(self.dataset_id)
            split_name = self.dataset_split if self.dataset_split in ds else list(ds.keys())[0]
            df = ds[split_name].to_pandas()
            if max_rows > 0:
                return df.head(max_rows)
            return df
        except Exception:
            if self.dataset_csv.exists():
                df = pd.read_csv(self.dataset_csv)
                if max_rows > 0:
                    return df.head(max_rows)
                return df
            raise

    def load_dataset_as_documents(self) -> List[Document]:
        df = self.load_dataset_dataframe()
        documents: List[Document] = []

        for idx, row in df.iterrows():
            row_dict = {k: v for k, v in row.to_dict().items()}
            content = "\n".join([f"{k}: {v}" for k, v in row_dict.items()])
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": f"huggingface://{self.dataset_id}",
                        "row_index": str(idx),
                        "doc_type": "dataset_row",
                    },
                )
            )

        return documents

    def load_external_documents(self) -> List[Document]:
        """Load PDF and text-like files from data/documents."""
        documents: List[Document] = []

        for path in self.docs_dir.rglob("*"):
            if not path.is_file():
                continue

            suffix = path.suffix.lower()
            if suffix == ".pdf":
                loader = PyPDFLoader(str(path))
                documents.extend(loader.load())
            elif suffix in {".txt", ".md", ".csv"}:
                loader = TextLoader(str(path), encoding="utf-8")
                documents.extend(loader.load())

        for doc in documents:
            doc.metadata.setdefault("source", "local_documents")
            doc.metadata.setdefault("doc_type", "external_document")

        return documents

    def load_all_documents(self) -> List[Document]:
        dataset_docs = self.load_dataset_as_documents()
        external_docs = self.load_external_documents()
        return dataset_docs + external_docs
