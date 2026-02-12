"""
Orchestrator: runs the agent pipeline and maintains conversation history.
Single entry point; state moves forward only; no loops. Handles errors and retries.
When you provide correct answers (feedback), retrieval is refined (retraining).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config import get_embedding_client, get_llm_client, load_config
from ingestion import load_documents, chunk_document
from ingestion.chunker import Chunk
from retrieval.store import VectorStore
from retrieval.reranker import build_reranker, no_rerank
from feedback.store import FeedbackStore

from agents.types import PipelineState, TurnMessage
from agents.query_agent import run_query_agent
from agents.retrieval_agent import run_retrieval_agent
from agents.analysis_agent import run_analysis_agent
from agents.risk_agent import run_risk_agent
from agents.guardrail_agent import run_guardrail_agent

logger = logging.getLogger(__name__)
MAX_CONVERSATION_TURNS = 200  # Loop guard: cap history so LLM never gets stuck in long context


class Orchestrator:
    """
    Builds and runs: Query -> Retrieval -> Analysis -> Risk -> Guardrail.
    Holds conversation history in memory. Uses feedback store to refine retrieval (retraining).
    On agent failure: retries once, then returns error dict. No infinite loops.
    """

    def __init__(self, config_path: Path | None = None):
        self.cfg = load_config(config_path)
        self._llm = get_llm_client(self.cfg)
        self._embed = get_embedding_client(self.cfg)
        self._model = (self.cfg.get("llm") or {}).get("model", "llama3.2")
        self._store: VectorStore | None = None
        self._rerank_fn = None
        self._conversation_history: list[TurnMessage] = []
        self._feedback = FeedbackStore()
        self._init_store()

    def _init_store(self) -> None:
        """Load documents, chunk, embed, and fill vector store."""
        data_cfg = self.cfg.get("data") or {}
        doc_dir = data_cfg.get("documents_dir")
        if isinstance(doc_dir, str):
            doc_dir = Path(doc_dir)
        if doc_dir and not doc_dir.is_absolute():
            doc_dir = Path(__file__).resolve().parent.parent / doc_dir
        if not doc_dir or not Path(doc_dir).exists():
            self._store = VectorStore(dimension=384)  # default for MiniLM
            return
        chunk_cfg = self.cfg.get("chunking") or {}
        docs = load_documents(Path(doc_dir))
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    min_chunk_chars=chunk_cfg.get("min_chunk_chars", 100),
                    max_chunk_chars=chunk_cfg.get("max_chunk_chars", 1200),
                )
            )
        if not all_chunks:
            self._store = VectorStore(dimension=384)
            self._add_feedback_chunks()
            return
        texts = [c.content for c in all_chunks]
        emb = self._embed(texts)
        dim = len(emb[0])
        self._store = VectorStore(dimension=dim)
        self._store.add(all_chunks, emb)
        self._add_feedback_chunks()
        rerank_cfg = self.cfg.get("retrieval") or {}
        if rerank_cfg.get("rerank"):
            self._rerank_fn = build_reranker()
        if self._rerank_fn is None:
            self._rerank_fn = no_rerank

    def _add_feedback_chunks(self) -> None:
        """Add feedback (correct answers) as synthetic chunks so retrieval can find them (retraining)."""
        if not self._store:
            return
        try:
            n = len(self._store._chunks)
        except Exception:
            n = 0
        if n == 0:
            return
        entries = self._feedback.list_entries()
        if not entries:
            return
        try:
            synth = []
            for e in entries:
                q = (e.get("query") or "").strip()
                a = (e.get("correct_answer") or "").strip()
                if not q or not a:
                    continue
                content = f"Query: {q}\nCorrect answer: {a}"
                c = Chunk(
                    chunk_id=f"feedback::{hash(q) % 10**8}",
                    doc_id="feedback",
                    doc_title="Feedback (correct answers)",
                    section_label="0",
                    content=content,
                    start_char=0,
                    end_char=len(content),
                )
                synth.append(c)
            if not synth:
                return
            texts = [c.content for c in synth]
            emb = self._embed(texts)
            self._store.add(synth, emb)
        except Exception as err:
            logger.warning("Could not add feedback chunks: %s", err)

    def chat(self, user_query: str) -> dict[str, Any]:
        """
        Run one turn: query -> retrieval -> analysis -> risk -> guardrail.
        Loop guard: reject duplicate consecutive user message; cap history length.
        On failure: retry step once, then return error dict.
        """
        user_query = user_query.strip()
        if not user_query:
            return {"answer": "", "citations": [], "risks": [], "risk_summary": "", "guardrail_passed": True, "error": "Empty query."}

        # Loop guard: same as last user message -> return last assistant answer to avoid LLM loop
        if self._conversation_history and self._conversation_history[-1].role == "user" and self._conversation_history[-1].content == user_query:
            prev = [m for m in self._conversation_history if m.role == "assistant"]
            last_a = prev[-1].content if prev else "Please ask a different question."
            return {"answer": last_a, "citations": [], "risks": [], "risk_summary": "", "guardrail_passed": True, "repeated": True}

        # Cap history so context does not grow unbounded (avoid stuck/long prompts)
        history = list(self._conversation_history)
        if len(history) >= MAX_CONVERSATION_TURNS:
            history = history[-(MAX_CONVERSATION_TURNS - 2):]

        state = PipelineState(query=user_query, conversation_history=history)
        result = self._run_pipeline(state)
        if "error" in result:
            return result
        answer = result["answer"]
        citations = result.get("citations", [])
        risks = result.get("risks", [])
        risk_summary = result.get("risk_summary", "")
        guardrail_passed = result.get("guardrail_passed", True)

        self._conversation_history.append(TurnMessage(role="user", content=user_query))
        self._conversation_history.append(TurnMessage(role="assistant", content=answer))
        if len(self._conversation_history) > MAX_CONVERSATION_TURNS:
            self._conversation_history = self._conversation_history[-MAX_CONVERSATION_TURNS:]

        return {
            "answer": answer,
            "citations": citations,
            "risks": risks,
            "risk_summary": risk_summary,
            "guardrail_passed": guardrail_passed,
        }

    def _run_pipeline(self, state: PipelineState) -> dict[str, Any]:
        """Run pipeline with one retry per step. Return dict with answer/error."""
        def run_step(name: str, fn):
            try:
                return fn(), None
            except Exception as e:
                logger.warning("Step %s failed: %s", name, e)
                try:
                    return fn(), None
                except Exception as e2:
                    return None, f"{name}: {e2}"

        state, err = run_step("query", lambda: run_query_agent(state, self._llm, self._model, self.cfg))
        if err:
            return {"error": err}
        # Apply feedback (retraining): refine query with stored correct answer if any
        if self._feedback.get_refinement(state.query):
            state.refined_query = self._feedback.get_refined_query(state.query)

        state, err = run_step("retrieval", lambda: run_retrieval_agent(state, self._embed, self._store, self._rerank_fn, self.cfg))
        if err:
            return {"error": err}

        state, err = run_step("analysis", lambda: run_analysis_agent(state, self._llm, self._model, self.cfg))
        if err:
            return {"error": err}

        state, err = run_step("risk", lambda: run_risk_agent(state, self._llm, self._model, self.cfg))
        if err:
            return {"error": err}

        state, err = run_step("guardrail", lambda: run_guardrail_agent(state, self._llm, self._model, self.cfg))
        if err:
            return {"error": err}

        answer = (state.analysis and state.analysis.answer) or "No answer generated."
        return {
            "answer": answer,
            "citations": (state.analysis and state.analysis.citations) or [],
            "risks": (state.risk and state.risk.risks) or [],
            "risk_summary": (state.risk and state.risk.summary) or "",
            "guardrail_passed": state.guardrail and state.guardrail.passed,
        }

    def chat_with_refined_query(
        self, user_query: str, refined_query_override: str, *, append_to_history: bool = True
    ) -> dict[str, Any]:
        """
        Run one turn using refined_query_override for retrieval (skip query agent).
        Used when retrying with correct/reference answer to improve retrieval.
        """
        state = PipelineState(
            query=user_query.strip(),
            refined_query=refined_query_override.strip(),
            conversation_history=list(self._conversation_history),
        )
        state = run_retrieval_agent(
            state, self._embed, self._store, self._rerank_fn, self.cfg
        )
        state = run_analysis_agent(state, self._llm, self._model, self.cfg)
        state = run_risk_agent(state, self._llm, self._model, self.cfg)
        state = run_guardrail_agent(state, self._llm, self._model, self.cfg)
        answer = (state.analysis and state.analysis.answer) or "No answer generated."
        citations = (state.analysis and state.analysis.citations) or []
        risks = (state.risk and state.risk.risks) or []
        risk_summary = (state.risk and state.risk.summary) or ""
        guardrail_passed = state.guardrail and state.guardrail.passed
        if append_to_history:
            self._conversation_history.append(TurnMessage(role="user", content=user_query))
            self._conversation_history.append(TurnMessage(role="assistant", content=answer))
        return {
            "answer": answer,
            "citations": citations,
            "risks": risks,
            "risk_summary": risk_summary,
            "guardrail_passed": guardrail_passed,
        }

    def get_history(self) -> list[TurnMessage]:
        return list(self._conversation_history)

    def reset_history(self) -> None:
        """Clear conversation history (e.g. for evaluation)."""
        self._conversation_history.clear()
