"""
Stores (query, correct_answer) pairs. Used to refine retrieval for future similar queries (retraining).
Exact match: if user query equals a stored query, we use its correct_answer to expand the retrieval query.
Optional: feedback can be merged into the vector store as synthetic chunks so they get retrieved.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.json"


class FeedbackStore:
    """Persist and look up correct answers for queries. No DB; single JSON file."""

    def __init__(self, path: Path | str | None = None):
        self._path = Path(path or _DEFAULT_PATH)
        self._entries: list[dict[str, str]] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._entries = data.get("entries", [])
        except Exception:
            self._entries = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump({"entries": self._entries}, f, indent=2)

    def add(self, query: str, correct_answer: str, doc_ids: list[str] | None = None) -> None:
        """Store a correct answer for this query. Overwrites if same query exists."""
        query = query.strip()
        correct_answer = correct_answer.strip()
        self._entries = [e for e in self._entries if (e.get("query") or "").strip() != query]
        self._entries.append({
            "query": query,
            "correct_answer": correct_answer,
            "doc_ids": doc_ids or [],
        })
        self._save()

    def get_refinement(self, query: str) -> str | None:
        """Exact match: return correct_answer if this query was stored, else None."""
        q = query.strip()
        for e in self._entries:
            if (e.get("query") or "").strip() == q:
                return (e.get("correct_answer") or "").strip() or None
        return None

    def get_refined_query(self, query: str) -> str:
        """Return query + correct_answer if we have feedback, else query."""
        refinement = self.get_refinement(query)
        if refinement:
            return f"{query.strip()} {refinement}"
        return query.strip()

    def list_entries(self) -> list[dict[str, Any]]:
        return list(self._entries)
