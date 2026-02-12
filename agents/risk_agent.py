"""
Risk Assessment Agent: identifies and summarizes legal/contract risks from the answer and context.
Responsibility: flag liability, termination, confidentiality, indemnification, etc. No memory.
"""
from __future__ import annotations

from typing import Any

from agents.llm import llm_call
from agents.types import PipelineState, RiskResult
from prompts import get_prompt


def run_risk_agent(state: PipelineState, client: Any, model: str, cfg: dict) -> PipelineState:
    """Set state.risk to risks and summary."""
    if not state.analysis:
        state.risk = RiskResult(risks=[], summary="No analysis to assess.")
        return state
    context = ""
    if state.retrieval and state.retrieval.chunks:
        context = "\n\n".join(
            f"{c.doc_title} §{c.section_label}: {c.content[:400]}"
            for c, _ in state.retrieval.chunks[:5]
        )
    user_content = f"Answer given to user:\n{state.analysis.answer}\n\nSupporting excerpts:\n{context}\n\nList risks and summary:"
    agent_cfg = (cfg.get("agents") or {}).get("risk") or {}
    system = get_prompt("risk_system") or "List risks (bullets), then Summary: one paragraph. Be concise."
    out = llm_call(
        client,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        temperature=agent_cfg.get("temperature", 0.0),
        max_tokens=agent_cfg.get("max_tokens", 1024),
    )
    lines = out.strip().split("\n")
    risks = [l.strip().lstrip("-•").strip() for l in lines if l.strip() and not l.strip().lower().startswith("summary")]
    summary = "No summary provided."
    for l in lines:
        if l.strip().lower().startswith("summary"):
            summary = l.split(":", 1)[-1].strip()
            break
    no_risk_phrases = ("no material risks", "no specific risks identified", "not applicable", "n/a")
    if risks:
        cleaned = [r for r in risks if r and not any(p in r.lower() for p in no_risk_phrases)]
        if not cleaned and len(risks) <= 2:
            risks = []
            summary = ""
        else:
            risks = cleaned
    if summary and summary.lower().strip() in ("not applicable", "n/a", ""):
        summary = ""
    state.risk = RiskResult(risks=risks, summary=summary)
    return state
