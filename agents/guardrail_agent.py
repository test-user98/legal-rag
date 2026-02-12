"""
Guardrail Agent: checks that the answer is grounded in retrieved chunks and flags unsupported claims.
Responsibility: validate citations exist in context; optionally strip ungrounded parts. No memory.
"""
from __future__ import annotations

from typing import Any

from agents.llm import llm_call
from agents.types import GuardrailResult, PipelineState
from prompts import get_prompt


def run_guardrail_agent(state: PipelineState, client: Any, model: str, cfg: dict) -> PipelineState:
    """Set state.guardrail; optionally replace answer with corrected_answer if FAIL."""
    if not state.analysis:
        state.guardrail = GuardrailResult(passed=True, message="No answer to check.")
        return state
    if not state.retrieval or not state.retrieval.chunks:
        state.guardrail = GuardrailResult(passed=True, message="No retrieval to check against.")
        return state
    context = "\n\n".join(
        f"{c.doc_title} §{c.section_label}: {c.content}"
        for c, _ in state.retrieval.chunks
    )
    user_content = f"Allowed excerpts:\n{context}\n\nAnswer to check:\n{state.analysis.answer}"
    agent_cfg = (cfg.get("agents") or {}).get("guardrail") or {}
    system = get_prompt("guardrail_system") or "Reply PASS or FAIL. If FAIL, next line: corrected answer."
    out = llm_call(
        client,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        temperature=agent_cfg.get("temperature", 0.0),
        max_tokens=agent_cfg.get("max_tokens", 512),
    )
    passed = "PASS" in out.split("\n")[0].upper()
    msg = "PASS" if passed else out.strip()
    corrected = None
    if not passed and "corrected answer" in out.lower():
        parts = out.split("\n")
        for i, p in enumerate(parts):
            if "correct" in p.lower() or (i > 0 and parts[i - 1].strip().upper().startswith("FAIL")):
                corrected = p.strip()
                break
    state.guardrail = GuardrailResult(passed=passed, message=msg, corrected_answer=corrected)
    if not passed and corrected and state.analysis:
        state.analysis = type(state.analysis)(answer=corrected, citations=state.analysis.citations)
    return state
