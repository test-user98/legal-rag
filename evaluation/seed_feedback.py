"""
Seed the feedback store from sample_queries.yaml (or any YAML with query + correct_answer).
After seeding, retrieval is refined for those queries (retraining) and synthetic chunks are added to the index.
Run: python evaluation/seed_feedback.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

import yaml
from feedback.store import FeedbackStore


def main() -> None:
    path = Path(__file__).parent / "sample_queries.yaml"
    if not path.exists():
        print("Missing", path)
        return
    with open(path, "r") as f:
        items = yaml.safe_load(f) or []
    store = FeedbackStore()
    for item in items:
        query = (item.get("query") or "").strip()
        correct = (item.get("correct_answer") or "").strip()
        if not query or not correct:
            continue
        doc_ids = item.get("expected_doc_ids") or []
        store.add(query, correct, doc_ids=doc_ids)
    print(f"Seeded {len(store.list_entries())} feedback entries. Restart the app so the orchestrator picks them up.")

if __name__ == "__main__":
    main()
