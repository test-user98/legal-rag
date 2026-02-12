"""
Analysis Agent: generates a precise, cited answer from retrieved chunks.
Responsibility: answer only from context; cite doc and section for each claim. Low temperature.
"""
from __future__ import annotations

from typing import Any

from agents.llm import llm_call
from agents.types import AnalysisResult, PipelineState
from prompts import get_prompt


def run_analysis_agent(state: PipelineState, client: Any, model: str, cfg: dict) -> PipelineState:
    """Set state.analysis to answer + citations."""
    if not state.retrieval or not state.retrieval.chunks:
        state.analysis = AnalysisResult(
            answer="No relevant contract sections were found for this question.",
            citations=[],
        )
        return state
    context_blocks = []
    for i, (chunk, _) in enumerate(state.retrieval.chunks, 1):
        context_blocks.append(
            f"[Excerpt {i}] {chunk.doc_title} (Section {chunk.section_label}):\n{chunk.content}"
        )
    context = "\n\n".join(context_blocks)
    user_content = f"Contract excerpts:\n\n{context}\n\nQuestion: {state.query}\n\nAnswer with citations:"
    agent_cfg = (cfg.get("agents") or {}).get("analysis") or {}
    system = get_prompt("analysis_system") or "Answer using ONLY the provided excerpts. Cite [Source: doc, Section X]. No preamble."
    answer = llm_call(
        client,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        temperature=agent_cfg.get("temperature", 0.1),
        max_tokens=agent_cfg.get("max_tokens", 2048),
    )
    citations = _extract_citations(state.retrieval.chunks)
    state.analysis = AnalysisResult(answer=answer.strip(), citations=citations)
    return state


def _extract_citations(chunks: list) -> list[dict[str, Any]]:
    """Build citation list from chunks for display."""
    return [
        {
            "doc_id": c.doc_id,
            "doc_title": c.doc_title,
            "section": c.section_label,
            "snippet": c.content[:300] + ("..." if len(c.content) > 300 else ""),
        }
        for c, _ in chunks
    ]
