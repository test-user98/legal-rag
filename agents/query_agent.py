"""
Query Agent: refines the user query for retrieval.
Responsibility: clarify intent, expand legal terms if needed, output a single retrieval-oriented query.
No memory; stateless. Uses low temperature for determinism.
"""
from __future__ import annotations

from typing import Any

from agents.llm import llm_call
from agents.types import PipelineState
from prompts import get_prompt


def run_query_agent(state: PipelineState, client: Any, model: str, cfg: dict) -> PipelineState:
    """Refine state.query into state.refined_query for retrieval."""
    history = state.conversation_history[-6:] if state.conversation_history else []
    history_text = "\n".join(
        f"{m.role}: {m.content}" for m in history
    ) if history else "No prior context."
    prompt = f"Conversation so far:\n{history_text}\n\nCurrent user question: {state.query}\n\nOutput only the refined retrieval query:"
    agent_cfg = (cfg.get("agents") or {}).get("query") or {}
    system = get_prompt("query_system") or "Output only the refined retrieval query, no preamble."
    out = llm_call(
        client,
        model,
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=agent_cfg.get("temperature", 0.0),
        max_tokens=agent_cfg.get("max_tokens", 256),
    )
    state.refined_query = out.strip() or state.query
    return state
