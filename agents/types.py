"""
Shared types for the agent pipeline.
State flows forward only; each step consumes and produces structured data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ingestion.chunker import Chunk


@dataclass
class TurnMessage:
    """A single message in conversation (user or assistant)."""
    role: str  # "user" | "assistant"
    content: str


@dataclass
class RetrievalResult:
    """Output of retrieval: ranked chunks with scores."""
    chunks: list[tuple[Chunk, float]]


@dataclass
class AnalysisResult:
    """Output of analysis agent: answer plus cited chunks."""
    answer: str
    citations: list[dict[str, Any]]  # e.g. [{"doc_id": "...", "section": "...", "snippet": "..."}]


@dataclass
class RiskResult:
    """Risk flags and summary."""
    risks: list[str]
    summary: str  # one-line or short paragraph


@dataclass
class GuardrailResult:
    """Result of guardrail check."""
    passed: bool
    message: str  # if not passed, what failed
    corrected_answer: str | None = None  # if we had to strip unsupported claims


@dataclass
class PipelineState:
    """
    State passed through the pipeline for one turn.
    Each agent reads what it needs and adds its output; orchestrator owns this.
    """
    query: str
    refined_query: str = ""
    retrieval: RetrievalResult | None = None
    analysis: AnalysisResult | None = None
    risk: RiskResult | None = None
    guardrail: GuardrailResult | None = None
    conversation_history: list[TurnMessage] = field(default_factory=list)
