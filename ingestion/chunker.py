"""
Clause-based chunking for legal documents.
Splits on section/clause boundaries (e.g. "1.", "2.") to preserve legal structure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.loader import LoadedDocument


@dataclass
class Chunk:
    """A single chunk with source and clause-level metadata for citations."""
    chunk_id: str
    doc_id: str
    doc_title: str
    section_label: str
    content: str
    start_char: int
    end_char: int


def clause_boundary_pattern() -> re.Pattern:
    """Match legal section numbering: "1.", "2.", "Section 1", "Article 2"."""
    return re.compile(
        r"^(?:\d+\.(?:\d+\.)*\s*|\d+\.\s+|Section\s+\d+|Article\s+\d+)\s*",
        re.IGNORECASE | re.MULTILINE,
    )


def extract_section_label(line: str) -> str:
    """Extract section number from a line (e.g. '1. Definition' -> '1')."""
    m = re.match(r"^(\d+(?:\.\d+)*\.?)\s*", line.strip())
    if m:
        return m.group(1).rstrip(".")
    m = re.match(r"^(?:Section|Article)\s+(\d+(?:\.\d+)*)", line.strip(), re.I)
    if m:
        return m.group(1)
    return "0"


def chunk_document(
    doc: LoadedDocument,
    *,
    min_chunk_chars: int = 100,
    max_chunk_chars: int = 1200,
) -> list[Chunk]:
    """
    Split document into clause-based chunks.
    Each chunk aligns to a section; long sections are split by paragraph.
    """
    pattern = clause_boundary_pattern()
    text = doc.content
    chunks: list[Chunk] = []
    matches = list(pattern.finditer(text))
    if not matches:
        if text.strip():
            content = text[:max_chunk_chars].strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::0",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_label="0",
                    content=content,
                    start_char=0,
                    end_char=min(len(text), max_chunk_chars),
                )
            )
        return chunks
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if len(section_text) < min_chunk_chars and section_text:
            # Keep small clauses as one chunk
            pass
        if not section_text:
            continue
        label = extract_section_label(section_text.split("\n")[0])
        if len(section_text) <= max_chunk_chars:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{label}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_label=label,
                    content=section_text,
                    start_char=start,
                    end_char=end,
                )
            )
        else:
            # Split by paragraphs
            parts = re.split(r"\n\s*\n", section_text)
            buf, pos_offset = "", start
            for j, p in enumerate(parts):
                if buf and len(buf) + len(p) + 2 > max_chunk_chars:
                    chunk_id = f"{doc.doc_id}::{label}_{j}"
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            doc_id=doc.doc_id,
                            doc_title=doc.title,
                            section_label=label,
                            content=buf.strip(),
                            start_char=pos_offset,
                            end_char=pos_offset + len(buf),
                        )
                    )
                    pos_offset += len(buf)
                    buf = p
                else:
                    buf = f"{buf}\n\n{p}" if buf else p
            if buf.strip():
                chunk_id = f"{doc.doc_id}::{label}_{len(parts)}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        section_label=label,
                        content=buf.strip(),
                        start_char=pos_offset,
                        end_char=end,
                    )
                )
    return chunks
