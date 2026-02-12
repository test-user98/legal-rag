# Multi-Agent RAG for Legal Contract Analysis

Console-based multi-agent RAG that answers natural-language questions over a corpus of legal contracts (NDAs, SLAs, DPAs, vendor agreements) with grounded, cited answers and risk indicators when applicable. No database; in-memory vector store and conversation history.

## Problem

Users need to ask questions about contracts and get precise answers that cite source document and section, with legal/contract risks surfaced only when relevant. The system must avoid hallucination (answer only from provided text), support multi-turn chat, and allow feedback (correct answers) to improve retrieval over time.

## Architecture

**Pipeline:** Query → Retrieval → Analysis → Risk → Guardrail.

| Agent      | Responsibility |
|-----------|----------------|
| **Query** | Refine user question into a retrieval-oriented query; preserve legal terms and numbers. |
| **Retrieval** | Embed query, cosine search, optional rerank. No LLM. |
| **Analysis** | Answer from retrieved chunks only; cite [Source: doc, Section X]. |
| **Risk** | List material legal/contract risks only when applicable; otherwise no risk section. |
| **Guardrail** | Verify every claim is supported by chunks; PASS/FAIL; optional correction. |

The **orchestrator** runs the pipeline, keeps conversation history in memory, and uses a feedback store to refine retrieval and (when seeded) add synthetic chunks. See [FLOW.md](FLOW.md) for detailed data flow and chunking.

## Setup

```bash
cd /path/to/legal-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Ollama (default):** Install [Ollama](https://ollama.ai), then `ollama pull llama3.2`. Config uses `config.yaml` (`llm.provider: ollama`, `llm.model: llama3.2`).
- **OpenAI:** Put `OPENAI_API_KEY=...` in a `.env` file at the project root (see `.env.example`). The app loads it via `python-dotenv` and switches to OpenAI (e.g. `gpt-4o-mini`).

Place contract `.txt` files in **`data/`**. Prompts are in **`prompts.txt`** (variables: `QUERY_SYSTEM`, `ANALYSIS_SYSTEM`, `RISK_SYSTEM`, `GUARDRAIL_SYSTEM`).

## Run

```bash
python main.py
```

Interactive loop: type a question, get answer + citations + risk flags (when applicable). Commands: `/history` (recent turns), `/quit` or `/exit`. Context is kept in memory for the session.

## Configuration

Edit `config.yaml` (or use env):

- **LLM:** `llm.provider` (ollama | openai), `llm.model`, `llm.temperature`, `llm.max_tokens`
- **Embedding:** `embedding.provider` (sentence-transformers | openai), `embedding.model`
- **Retrieval:** `retrieval.top_k`, `retrieval.rerank`, `retrieval.rerank_top_n`
- **Chunking:** `chunking.min_chunk_chars`, `chunking.max_chunk_chars`
- **Data:** `data.documents_dir`

Env overrides: `RAG_LLM_PROVIDER`, `RAG_LLM_MODEL`, `RAG_EMBEDDING_PROVIDER`, `RAG_EMBEDDING_MODEL`, `OPENAI_API_KEY`, `OLLAMA_HOST`.

## Design choices

- **Chunking:** Clause-based (section boundaries like `1.`, `2.`, then paragraph split if over `max_chunk_chars`). Preserves sections for accurate citations.
- **Embedding:** Default `sentence-transformers` (e.g. `all-MiniLM-L6-v2`); optional OpenAI via config.
- **Retrieval:** Cosine similarity, top_k, optional cross-encoder rerank.
- **Prompts:** One system prompt per agent in `prompts.txt`; low temperature for determinism.

## Evaluation

See **[evaluation/EVALUATION.md](evaluation/EVALUATION.md)** for what we evaluate (retrieval relevance, answer term presence), why it matters, and limitations.

```bash
python evaluation/run_sample_queries.py
python evaluation/run_sample_queries.py --report   # writes evaluation/reports/latest.json
python evaluation/seed_feedback.py                 # load correct_answer into feedback store
```

## Project layout

```
├── main.py              # Entry: python main.py
├── config.yaml          # LLM, embedding, retrieval, chunking
├── prompts.txt          # Agent system prompts
├── requirements.txt
├── FLOW.md              # Detailed flow and chunking
├── app/                  # Console UI
├── agents/              # Query, Retrieval, Analysis, Risk, Guardrail, Orchestrator
├── config/              # load_config, get_llm_client, get_embedding_client
├── ingestion/           # Document load, clause-based chunker
├── retrieval/           # Vector store, reranker
├── feedback/            # FeedbackStore (query → correct_answer)
├── prompts/             # get_prompt() from prompts.txt
├── data/                # Contract .txt files
└── evaluation/          # sample_queries.yaml, run_sample_queries.py, seed_feedback.py
```

## Limitations

- No persistence: documents and chat history are in memory; restart clears state.
- Reranker adds latency; disable in config if needed.
- Guardrail corrections are best-effort. System answers from the provided corpus only; no drafting or legal advice.
