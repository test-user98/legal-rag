"""
Re-ranking of retrieved chunks using a cross-encoder for better relevance.
Optional; can be disabled in config.
"""
from __future__ import annotations

from typing import Callable

from ingestion.chunker import Chunk


def build_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """
    Return a rerank function: (query: str, items: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]].
    Uses sentence-transformers cross-encoder for query-document relevance.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        return None
    model = CrossEncoder(model_name)

    def rerank(query: str, pairs: list[tuple[Chunk, float]], top_n: int = 4) -> list[tuple[Chunk, float]]:
        if not pairs:
            return []
        query_doc_pairs = [(query, c.content) for c, _ in pairs]
        scores = model.predict(query_doc_pairs)
        indexed = list(zip(pairs, scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return [p for p, _ in indexed[:top_n]]

    return rerank


def no_rerank(_query: str, pairs: list[tuple[Chunk, float]], top_n: int | None = None) -> list[tuple[Chunk, float]]:
    """Passthrough: return pairs unchanged (optionally trim to top_n)."""
    if top_n is not None:
        return pairs[:top_n]
    return pairs
