# Evaluation

## What we evaluate

1. **Retrieval relevance**  
   For each sample query we have optional `expected_doc_ids`. We check whether at least one of those document IDs appears in the **cited** chunks (i.e. in the top retrievals used for the answer).  
   **Why it matters**: If retrieval does not surface the right document, the answer cannot be grounded in the correct contract; this metric catches retrieval failures.

2. **Answer faithfulness (term-based)**  
   For each sample query we have optional `expected_terms` (e.g. "30 days", "72 hours", "99.5%"). We check that the model's answer contains each term (case-insensitive substring).  
   **Why it matters**: Legal answers must preserve exact numbers and key terms; this is a simple, automatable check that the RAG output preserves critical facts.

3. **Optional: correct-answer retry**  
   When a query has `correct_answer` and validation fails, we retry the pipeline using that text to refine retrieval. This tests that the system can improve when given a reference answer (e.g. for feedback/retraining).

## How to run

- **Golden set**: `evaluation/sample_queries.yaml` (fields: `query`, `expected_doc_ids`, `expected_terms`, optional `correct_answer`).
- **Run**: `python evaluation/run_sample_queries.py`. Use `--report` to write `evaluation/reports/latest.json`.
- **Retraining**: `python evaluation/seed_feedback.py` loads `correct_answer` entries into the feedback store so retrieval can use them.

## Limitations of our evaluation approach

- **Small golden set**: The number of sample queries is limited; results are not statistically robust and may not generalize to all contract types or phrasings.
- **Heuristic term matching**: We use substring presence for `expected_terms`. Paraphrases or slight wording changes are not counted as correct; we do not use an LLM-as-judge for semantic equivalence.
- **No automatic citation accuracy score**: We do not currently verify that each citation (doc, section) exactly matches the source of the claim; that could be added as a separate metric.
- **Pipeline and LLM dependency**: Eval runs the full pipeline (including LLM calls). It is slower and requires Ollama or OpenAI to be available; flaky networks or model changes can affect results.
