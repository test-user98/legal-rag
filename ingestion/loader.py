"""
Document loading for legal corpus.
Reads plain-text contract files from the configured data directory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from dataclasses import dataclass


@dataclass
class LoadedDocument:
    """A single loaded document with source metadata."""
    doc_id: str
    title: str
    content: str
    path: Path | None = None


def load_documents(documents_dir: Path) -> list[LoadedDocument]:
    """
    Load all .txt documents from the given directory.
    doc_id is derived from stem; title from first non-empty line when possible.
    """
    docs: list[LoadedDocument] = []
    if not documents_dir.exists():
        return docs
    for path in sorted(documents_dir.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            continue
        stem = path.stem
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        title = lines[0] if lines else stem
        docs.append(
            LoadedDocument(
                doc_id=stem,
                title=title,
                content=text,
                path=path,
            )
        )
    return docs
