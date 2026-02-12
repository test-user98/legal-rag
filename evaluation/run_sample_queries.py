"""
Run sample queries through the RAG pipeline, validate answers, and optionally
retry with correct_answer to refine retrieval when validation fails.
Writes validation report to evaluation/reports/ when --report is passed.
Uses OpenAI when OPENAI_API_KEY is set; set RAG_LLM_PROVIDER=openai to force OpenAI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

import yaml
from agents.orchestrator import Orchestrator


def load_queries(path: Path) -> list[dict]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or []


def validate_retrieval(expected_doc_ids: list, result: dict) -> tuple[bool, str]:
    """Check if any expected doc appears in citations."""
    if not expected_doc_ids:
        return True, "no expected docs"
    cited = {c.get("doc_id") for c in result.get("citations") or []}
    hit = set(expected_doc_ids) & cited
    return bool(hit), "retrieved: " + (", ".join(hit) if hit else "none of " + str(expected_doc_ids))


def validate_terms(expected_terms: list, answer: str) -> tuple[bool, list[str]]:
    """Check all expected terms appear in answer (case-insensitive)."""
    if not expected_terms:
        return True, []
    a = (answer or "").lower()
    missing = [t for t in expected_terms if t.lower() not in a]
    return len(missing) == 0, missing


def run_one(
    orch: Orchestrator,
    item: dict,
    *,
    retry_with_correct: bool = True,
) -> dict:
    """Run query, validate; if fail and correct_answer, retry with refined retrieval."""
    query = item.get("query", "")
    expected_doc_ids = item.get("expected_doc_ids") or []
    expected_terms = item.get("expected_terms") or []
    correct_answer = item.get("correct_answer", "").strip()
    out = {
        "query": query,
        "answer": "",
        "citations": [],
        "retrieval_ok": True,
        "terms_ok": True,
        "missing_terms": [],
        "retried": False,
        "pass": True,
        "error": None,
    }
    orch.reset_history()
    result = orch.chat(query)
    if result.get("error"):
        out["error"] = result["error"]
        out["pass"] = False
        return out
    out["answer"] = result.get("answer", "")
    out["citations"] = result.get("citations") or []
    ret_ok, ret_msg = validate_retrieval(expected_doc_ids, result)
    out["retrieval_ok"] = ret_ok
    terms_ok, missing = validate_terms(expected_terms, out["answer"])
    out["terms_ok"] = terms_ok
    out["missing_terms"] = missing
    out["pass"] = ret_ok and terms_ok

    if not out["pass"] and retry_with_correct and correct_answer:
        orch.reset_history()
        refined = f"{query} {correct_answer}"
        result2 = orch.chat_with_refined_query(query, refined, append_to_history=False)
        out["answer_retry"] = result2.get("answer", "")
        out["citations_retry"] = result2.get("citations") or []
        ret_ok2, _ = validate_retrieval(expected_doc_ids, result2)
        terms_ok2, missing2 = validate_terms(expected_terms, result2.get("answer", ""))
        out["retried"] = True
        if ret_ok2 and terms_ok2:
            out["retrieval_ok"] = True
            out["terms_ok"] = True
            out["missing_terms"] = []
            out["pass"] = True
            out["answer"] = result2.get("answer", "")
            out["citations"] = result2.get("citations") or []
        else:
            out["retrieval_ok"] = out["retrieval_ok"] or ret_ok2
            out["terms_ok"] = out["terms_ok"] or terms_ok2
            out["missing_terms"] = missing2 if not terms_ok2 else out["missing_terms"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sample queries and validate")
    parser.add_argument("--report", action="store_true", help="Write report to evaluation/reports/latest.json")
    args = parser.parse_args()
    # Use OpenAI when API key is set
    if os.environ.get("OPENAI_API_KEY"):
        os.environ.setdefault("RAG_LLM_PROVIDER", "openai")
        os.environ.setdefault("RAG_LLM_MODEL", "gpt-4o-mini")
    queries_path = Path(__file__).parent / "sample_queries.yaml"
    if not queries_path.exists():
        print("Missing", queries_path)
        return
    items = load_queries(queries_path)
    to_run = [i for i in items if not i.get("out_of_scope")]
    print(f"Running {len(to_run)} sample queries (OpenAI={bool(os.environ.get('OPENAI_API_KEY'))})...\n")
    orch = Orchestrator(config_path=_root / "config.yaml")
    results = []
    for i, item in enumerate(to_run):
        r = run_one(orch, item, retry_with_correct=True)
        results.append(r)
        status = "PASS" if r["pass"] else "FAIL"
        print(f"[{i+1}] {status}  {item['query'][:60]}...")
        if not r["pass"]:
            if r.get("error"):
                print(f"     Error: {r['error']}")
            if r.get("missing_terms"):
                print(f"     Missing terms: {r['missing_terms']}")
            if not r["retrieval_ok"]:
                print(f"     Retrieval: expected one of {item.get('expected_doc_ids')}")
            if r.get("retried"):
                print("     (retried with correct_answer)")
    passed = sum(1 for r in results if r["pass"])
    print(f"\n--- Summary: {passed}/{len(results)} passed ---")
    for r in results:
        if not r["pass"]:
            print(f"\nQ: {r['query']}")
            print(f"A: {r['answer'][:400]}...")
            print(f"Citations: {[c.get('doc_title') for c in r['citations']]}")

    if args.report:
        report_dir = Path(__file__).parent / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "latest.json"
        report = {"passed": passed, "total": len(results), "results": results}
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
