"""
RAG pipeline for AutoStream agent.
Loads the knowledge base markdown, splits into chunks,
embeds with sentence-transformers, and indexes with FAISS.
"""

import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Load model once at import time ──────────────────────────────────────────
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

# ── Load and chunk the knowledge base ───────────────────────────────────────
_KB_PATH = Path(__file__).parent / "knowledge_base.md"


def _load_chunks() -> list[str]:
    """Split the markdown KB into non-empty paragraphs."""
    text = _KB_PATH.read_text(encoding="utf-8")
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    return chunks


_CHUNKS = _load_chunks()
_EMBEDDINGS = _MODEL.encode(_CHUNKS, convert_to_numpy=True).astype("float32")

# Build FAISS index
_DIM = _EMBEDDINGS.shape[1]
_INDEX = faiss.IndexFlatL2(_DIM)
_INDEX.add(_EMBEDDINGS)


# ── Public API ───────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = 3) -> str:
    """
    Retrieve the most relevant knowledge base chunks for a query.

    Args:
        query:  The user's question.
        top_k:  Number of chunks to return.

    Returns:
        A single string with the top-k chunks joined by newlines.
    """
    query_vec = _MODEL.encode([query], convert_to_numpy=True).astype("float32")
    _, indices = _INDEX.search(query_vec, top_k)
    results = [_CHUNKS[i] for i in indices[0] if i < len(_CHUNKS)]
    return "\n\n".join(results)
