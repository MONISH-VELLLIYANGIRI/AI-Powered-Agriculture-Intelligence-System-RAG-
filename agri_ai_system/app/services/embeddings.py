import os
from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings


BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
ENV_EXAMPLE_FILE = BASE_DIR / ".env.example"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE)
elif ENV_EXAMPLE_FILE.exists():
    load_dotenv(dotenv_path=ENV_EXAMPLE_FILE)


@lru_cache(maxsize=1)
def get_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Return a HuggingFace embedding backend with low-disk defaults.

    Default backend uses Hugging Face Inference API to avoid local Torch installs.
    Set EMBEDDING_BACKEND=local to use local sentence-transformers.
    """
    backend = os.getenv("EMBEDDING_BACKEND", "inference_api").lower()

    if backend == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model_name)

    api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
    if not api_token:
        raise ValueError(
            "Missing Hugging Face token. Set HUGGINGFACEHUB_API_TOKEN for EMBEDDING_BACKEND=inference_api "
            "or set EMBEDDING_BACKEND=local."
        )

    return HuggingFaceEndpointEmbeddings(
        model=model_name,
        provider="hf-inference",
        huggingfacehub_api_token=api_token,
    )
