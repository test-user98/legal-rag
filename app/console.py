"""
Console entry point: interactive multi-turn chat with the RAG pipeline.
Displays answer, citations, and risk flags. Context kept in memory for the session.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from agents.orchestrator import Orchestrator


def main() -> None:
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    orch = Orchestrator(config_path=config_path)
    print("Legal Contract RAG — Chat with the RAG pipeline. Commands: /quit, /history\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not q:
            continue
        if q.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Bye.")
            break
        if q.lower() == "/history":
            for m in orch.get_history():
                print(f"  {m.role}: {m.content[:200]}{'...' if len(m.content) > 200 else ''}")
            continue
        result = orch.chat(q)
        if result.get("error"):
            print("\nError:", result["error"])
            print()
            continue
        if result.get("repeated"):
            print("(Same question as last; repeating last answer.)")
        print("\nAnswer:", result["answer"])
        if result.get("citations"):
            print("\nCitations:")
            for c in result["citations"]:
                print(f"  - {c.get('doc_title', '')} (Section {c.get('section', '')})")
        if result.get("risks"):
            print("\nRisk flags:")
            for r in result["risks"]:
                print(f"  - {r}")
            if result.get("risk_summary"):
                print("Risk summary:", result["risk_summary"])
        if not result.get("guardrail_passed"):
            print("(Guardrail: some claims were corrected for grounding.)")
        print()


if __name__ == "__main__":
    main()
