"""
Retrieval Agent: runs embedding + vector search + optional rerank.
Responsibility: return ranked chunks for the refined query. No LLM; deterministic.
"""
from __future__ import annotations

from typing import Any, Callable

from agents.types import PipelineState, RetrievalResult


def run_retrieval_agent(
    state: PipelineState,
    embed_fn: Callable[[list[str]], list[list[float]]],
    store: Any,
    rerank_fn: Callable[[str, list, int], list] | None,
    cfg: dict,
) -> PipelineState:
    """Set state.retrieval to ranked chunks."""
    query = state.refined_query or state.query
    top_k = (cfg.get("retrieval") or {}).get("top_k", 8)
    rerank_enabled = (cfg.get("retrieval") or {}).get("rerank", False)
    rerank_top_n = (cfg.get("retrieval") or {}).get("rerank_top_n", 4)
    q_emb = embed_fn([query])[0]
    pairs = store.search(q_emb, top_k=top_k)
    if rerank_fn and rerank_enabled and pairs:
        pairs = rerank_fn(query, pairs, top_n=rerank_top_n)
    state.retrieval = RetrievalResult(chunks=pairs)
    return state
