"""
In-memory vector store for document chunks.
No persistent DB; supports add and similarity search.
"""
from __future__ import annotations

import numpy as np
from typing import List

from ingestion.chunker import Chunk


class VectorStore:
    """
    In-memory vector store. Stores chunk embeddings and metadata for retrieval.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension
        self._vectors: np.ndarray | None = None
        self._chunks: list[Chunk] = []
        self._texts: list[str] = []

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks and their embeddings. embeddings[i] corresponds to chunks[i]."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length must match")
        vecs = np.array(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dimension:
            raise ValueError(f"Embeddings must be (n, {self.dimension})")
        if self._vectors is None:
            self._vectors = vecs
        else:
            self._vectors = np.vstack([self._vectors, vecs])
        self._chunks.extend(chunks)
        self._texts.extend(c.content for c in chunks)

    def search(self, query_embedding: list[float], top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Return top_k chunks by cosine similarity. Returns (chunk, score) pairs."""
        if self._vectors is None or len(self._chunks) == 0:
            return []
        q = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        v = self._vectors
        vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        scores = np.dot(vn, qn.T).ravel()
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self._chunks[i], float(scores[i])) for i in idx]

    def __len__(self) -> int:
        return len(self._chunks)
