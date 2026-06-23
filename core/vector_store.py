import os
import uuid

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

BASE_CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_content"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
ACTIVE_STORE_FILE = os.path.join(BASE_CHROMA_DIR, "active_store.txt")

_embeddings = None
_chroma_client = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


def _release_client() -> None:
    """Drop client reference — never stop Chroma's shared system (breaks re-connect)."""
    global _chroma_client
    _chroma_client = None


def _set_active_store(path: str) -> None:
    os.makedirs(BASE_CHROMA_DIR, exist_ok=True)
    with open(ACTIVE_STORE_FILE, "w", encoding="utf-8") as f:
        f.write(path)


def _get_active_store() -> str | None:
    if not os.path.exists(ACTIVE_STORE_FILE):
        return None
    with open(ACTIVE_STORE_FILE, encoding="utf-8") as f:
        path = f.read().strip()
    return path if path and os.path.exists(path) else None


def _new_store_path() -> str:
    os.makedirs(BASE_CHROMA_DIR, exist_ok=True)
    return os.path.join(BASE_CHROMA_DIR, f"session_{uuid.uuid4().hex[:12]}")


def build_vector_store(text: str, source_type: str = "meeting") -> Chroma:
    global _chroma_client

    _release_client()
    store_path = _new_store_path()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    if not chunks:
        raise ValueError("Content produced zero chunks — it may be empty or too short.")

    docs = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i, "source_type": source_type},
        )
        for i, chunk in enumerate(chunks)
    ]

    _chroma_client = Chroma.from_documents(
        documents=docs,
        embedding=_get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=store_path,
    )
    _set_active_store(store_path)
    return _chroma_client


def load_vector_store() -> Chroma:
    global _chroma_client

    if _chroma_client is not None:
        return _chroma_client

    store_path = _get_active_store()
    if not store_path:
        raise RuntimeError(
            "No vector store found. Process a meeting first to build the knowledge base."
        )

    _chroma_client = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=store_path,
    )
    return _chroma_client


def get_retriever(vector_store: Chroma, k: int = 5):
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 12, "lambda_mult": 0.7},
    )
