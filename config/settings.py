"""
Configuration management for the RAG system.
Models and behavior are configurable via config.yaml and env overrides.
Loads .env from project root so OPENAI_API_KEY can be set there.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml

# Load .env from project root (optional; no-op if python-dotenv not installed or no .env)
try:
    from dotenv import load_dotenv
    _root = Path(__file__).resolve().parent.parent
    load_dotenv(_root / ".env")
except ImportError:
    pass
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Defaults
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load config from YAML; env vars override where applicable."""
    p = path or Path(os.environ.get("RAG_CONFIG", str(DEFAULT_CONFIG_PATH)))
    if not p.exists():
        return _default_config()
    with open(p, "r") as f:
        cfg = yaml.safe_load(f) or {}
    merged = {**_default_config(), **cfg}
    # Prefer OpenAI when API key is set (so user can just set OPENAI_API_KEY)
    if os.environ.get("OPENAI_API_KEY"):
        merged.setdefault("llm", {})
        merged["llm"] = {
            **merged["llm"],
            "provider": os.environ.get("RAG_LLM_PROVIDER", "openai"),
            "model": os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini"),
            "api_key": os.environ.get("OPENAI_API_KEY"),
        }
    return merged


def _default_config() -> dict[str, Any]:
    return {
        "llm": {
            "provider": os.environ.get("RAG_LLM_PROVIDER", "ollama"),
            "model": os.environ.get("RAG_LLM_MODEL", "llama3.2"),
            "base_url": os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            "api_key": os.environ.get("OPENAI_API_KEY", ""),
            "temperature": 0.1,
            "max_tokens": 2048,
        },
        "embedding": {
            "provider": os.environ.get("RAG_EMBEDDING_PROVIDER", "sentence-transformers"),
            "model": os.environ.get("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            "api_key": os.environ.get("OPENAI_API_KEY", ""),
        },
        "retrieval": {
            "top_k": 8,
            "rerank": True,
            "rerank_top_n": 4,
        },
        "chunking": {
            "strategy": "clause",
            "min_chunk_chars": 100,
            "max_chunk_chars": 1200,
        },
        "agents": {
            "query": {"temperature": 0.0, "max_tokens": 256},
            "analysis": {"temperature": 0.1, "max_tokens": 2048},
            "risk": {"temperature": 0.0, "max_tokens": 1024},
            "guardrail": {"temperature": 0.0, "max_tokens": 512},
        },
        "data": {
            "documents_dir": Path(__file__).resolve().parent.parent / "data",
        },
    }


def get_llm_client(cfg: dict[str, Any]):
    """Return LLM client (Ollama or OpenAI) from config."""
    from openai import OpenAI
    llm = cfg.get("llm") or {}
    provider = llm.get("provider", "ollama")
    if provider == "openai":
        return OpenAI(api_key=llm.get("api_key") or os.environ.get("OPENAI_API_KEY"))
    base = llm.get("base_url", "http://localhost:11434")
    return OpenAI(base_url=f"{base.rstrip('/')}/v1", api_key="ollama")


def get_embedding_client(cfg: dict[str, Any]):
    """Return embedding function from config (callable that takes list of strings, returns list of vectors)."""
    emb = cfg.get("embedding") or {}
    provider = emb.get("provider", "sentence-transformers")
    model_name = emb.get("model", "all-MiniLM-L6-v2")
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=emb.get("api_key") or os.environ.get("OPENAI_API_KEY"))
        def embed(texts: list[str]):
            r = client.embeddings.create(model=model_name, input=texts)
            return [e.embedding for e in r.data]
        return embed
    # sentence-transformers
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, show_progress_bar=False).tolist()
