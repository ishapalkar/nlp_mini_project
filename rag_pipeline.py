"""
RAG pipeline utilities for PDF clause analysis.

Pipeline:
Text -> Chunking -> Embeddings -> FAISS -> Retriever -> Relevant context
"""

from functools import lru_cache
from typing import List, Tuple

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# Requested import path from the requirement.
try:
    from langchain.vectorstores import FAISS
except ImportError:  # Compatibility fallback.
    from langchain_community.vectorstores import FAISS

try:
    from langchain.schema import Document
except ImportError:
    from langchain_core.documents import Document


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_text_into_chunks(text: str) -> List[str]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


@lru_cache(maxsize=1)
def get_embeddings_model() -> HuggingFaceEmbeddings:
    """Load embedding model once and reuse it."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_faiss_index(chunks: List[str]) -> FAISS:
    """Create a FAISS vector index from chunk documents."""
    documents = [Document(page_content=chunk) for chunk in chunks]
    embeddings = get_embeddings_model()
    return FAISS.from_documents(documents, embeddings)


def retrieve_relevant_chunks(vector_db: FAISS, query: str, k: int = 3) -> List[str]:
    """Retrieve top-k relevant chunks from FAISS retriever."""
    retriever = vector_db.as_retriever(search_kwargs={"k": k})

    if hasattr(retriever, "invoke"):
        docs = retriever.invoke(query)
    else:
        docs = retriever.get_relevant_documents(query)

    return [doc.page_content for doc in docs if getattr(doc, "page_content", "").strip()]


def build_retrieved_context(text: str, query: str | None = None, k: int = 3) -> Tuple[str, int, int]:
    """
    End-to-end RAG context builder.
    Returns:
    - combined retrieved context
    - total chunks count
    - retrieved chunks count
    """
    chunks = split_text_into_chunks(text)
    if not chunks:
        return "", 0, 0

    vector_db = create_faiss_index(chunks)
    retrieval_query = (query or text).strip()
    retrieved_chunks = retrieve_relevant_chunks(vector_db, retrieval_query, k=k)
    context = "\n\n".join(retrieved_chunks).strip()
    return context, len(chunks), len(retrieved_chunks)
