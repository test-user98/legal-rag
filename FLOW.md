# Flow: From Start to Answer

## 1. You start the app

```bash
python main.py
```

- **main.py** calls `app.console.main()`.
- **console** loads config from `config.yaml` (and `.env` for `OPENAI_API_KEY`), creates one **Orchestrator**, then runs a loop: `input("You: ")` → `orch.chat(q)` → print answer, citations, risks.

---

## 2. Orchestrator startup (once)

When `Orchestrator(config_path)` is created:

1. **Config** — `config.yaml` + env (LLM provider/model, embedding model, retrieval top_k, rerank on/off, chunk sizes, `data.documents_dir`).
2. **LLM client** — Ollama or OpenAI from config.
3. **Embedding function** — sentence-transformers or OpenAI embeddings.
4. **Vector store**:
   - Load all `.txt` files from **data/**.
   - **Chunk** each doc by clauses (sections like "1.", "2.") → list of `Chunk` (doc_id, section_label, content).
   - **Embed** all chunk texts and **add** to an in-memory **VectorStore** (cosine search).
   - If you ran **seed_feedback**, feedback (query + correct_answer) is added as extra synthetic chunks.
5. **Reranker** — optional cross-encoder to rerank retrieval hits (on by default in config).
6. **FeedbackStore** — loads `data/feedback.json` (query → correct_answer) for refining retrieval later.

So at startup: **documents → chunks → embeddings → vector store**; everything else is ready for one pipeline per turn.

---

## 3. Each turn: you type a question

Console passes your string to `orch.chat(user_query)`.

### 3.1 Guards (no pipeline run in these cases)

- **Empty query** → return error message.
- **Same as last user message** → return last assistant answer (no new LLM call; avoids loops).
- **History length** → only last N turns are kept so context doesn’t grow forever.

### 3.2 Pipeline (one shared state object, passed step to step)

A **PipelineState** is created with: `query` = your question, `conversation_history` = recent turns. Then:

| Step | Agent | What it does |
|------|--------|--------------|
| **1. Query** | Query agent | LLM (with prompt from `prompts.txt` → QUERY_SYSTEM) turns your question into a **refined query** for retrieval (keeps legal terms, numbers, doc names). Result: `state.refined_query`. If FeedbackStore has a correct answer for this exact query, retrieval query is **refined** with that text (retraining). |
| **2. Retrieval** | Retrieval agent | Embeds `state.refined_query`, runs **vector search** on the store (top_k chunks), optionally **reranks** them. Result: `state.retrieval` = list of (chunk, score). No LLM. |
| **3. Analysis** | Analysis agent | LLM (prompt → ANALYSIS_SYSTEM) gets the **retrieved chunks** + your original **query**. It writes an **answer using only those chunks** and **citations** [Source: doc, Section X]. Result: `state.analysis` (answer + citations). |
| **4. Risk** | Risk agent | LLM (prompt → RISK_SYSTEM) gets the **answer** + **chunks**. It returns **risk bullets** and a short **summary**. Result: `state.risk`. |
| **5. Guardrail** | Guardrail agent | LLM (prompt → GUARDRAIL_SYSTEM) checks that the **answer** is supported by the **chunks** (PASS/FAIL). If FAIL, it can **correct** the answer. Result: `state.guardrail`; optionally `state.analysis.answer` is replaced by the corrected text. |

Each step is run with **one retry** on failure; if it still fails, the orchestrator returns an **error** dict and the console shows it.

### 3.3 After the pipeline

- **History** is updated: append (user, your question) and (assistant, final answer).
- Orchestrator **returns** a dict: `answer`, `citations`, `risks`, `risk_summary`, `guardrail_passed`.

### 3.4 Console output

- Prints **answer**.
- Prints **citations** (doc title, section).
- Prints **risk flags** and **risk summary**.
- If guardrail corrected something, prints a note.

---

## 4. Data flow (one turn)

```
You: "What is the notice period for terminating the NDA?"
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  PipelineState: query, conversation_history (recent turns)      │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼  Query agent (LLM) → refined_query
        │  (+ optional feedback: refined_query += correct_answer)
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Retrieval: embed(refined_query) → vector search → top_k chunks  │
│            → optional rerank → state.retrieval                  │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼  Analysis agent (LLM): chunks + query → answer + citations
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Risk agent (LLM): answer + chunks → risks, summary             │
│  Guardrail agent (LLM): answer vs chunks → PASS or correct      │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
  answer, citations, risks, risk_summary, guardrail_passed
        │
        ▼
  Console prints them; history gets one more user + assistant turn.
```

---

## 5. Where things live

- **Config**: `config.yaml`, `.env` (e.g. OPENAI_API_KEY).
- **Prompts**: `prompts.txt` (variables QUERY_SYSTEM, ANALYSIS_SYSTEM, RISK_SYSTEM, GUARDRAIL_SYSTEM).
- **Contracts**: `data/*.txt` → loaded once at startup, chunked, embedded, in-memory vector store.
- **Feedback / retraining**: `data/feedback.json`; seed with `python evaluation/seed_feedback.py`; orchestrator uses it to refine retrieval and (if seeded) adds feedback as synthetic chunks.
- **Context**: In-memory list of (user, assistant) turns in the orchestrator; no database.

---

## 6. When you say something: behind the hood (exact sequence)

1. **Console** takes your string, passes it to `orch.chat(your_string)`.
2. **Orchestrator** checks: empty? same as last? then applies history cap and creates `PipelineState(query=your_string, conversation_history=...)`.
3. **Query agent**: Your question + last 6 turns are sent to the **LLM** with the QUERY_SYSTEM prompt. The LLM returns a **single string** (the refined query). That string is stored in `state.refined_query`. If the feedback store has a stored correct answer for your exact question, the orchestrator appends it to `refined_query` so retrieval sees it.
4. **Retrieval agent**: `state.refined_query` (or your original query if none) is turned into a **vector** via the embedding function. That vector is compared to every chunk vector in the store (cosine similarity). Top **top_k** (e.g. 8) chunks are kept. If rerank is on, a cross-encoder scores (refined_query, chunk text) and the list is re-sorted and trimmed to **rerank_top_n** (e.g. 4). Result: `state.retrieval` = list of `(Chunk, score)`.
5. **Analysis agent**: The **retrieved chunks** (their text + doc/section) and your **original question** are sent to the LLM with the ANALYSIS_SYSTEM prompt. The LLM returns an answer and the code attaches **citations** from the chunk metadata (doc_id, doc_title, section_label, snippet). Result: `state.analysis`.
6. **Risk agent**: The answer and chunk texts are sent to the LLM with RISK_SYSTEM; it returns bullets + summary. Result: `state.risk`.
7. **Guardrail agent**: The answer and chunk texts are sent to the LLM with GUARDRAIL_SYSTEM; it returns PASS or FAIL and optionally a corrected answer. If FAIL and a correction is given, `state.analysis.answer` is replaced. Result: `state.guardrail`.
8. Orchestrator appends (user, your_string) and (assistant, final answer) to **conversation_history**, then returns the dict to the console.
9. **Console** prints answer, citations, risks, risk_summary, and any guardrail note.

So behind the hood: **one LLM call for query refinement**, then **embedding + vector search + optional rerank** (no LLM), then **three LLM calls** (analysis, risk, guardrail) on the retrieved chunks and your question.

---

## 7. Chunking: how it's done

- **Input**: One loaded document (e.g. `nda_acme_vendor.txt`) as a single string plus `doc_id`, `title`.
- **Strategy**: **Clause-based**. The code looks for **section boundaries**: lines that start with `1.`, `2.`, `1.1`, or `Section 1`, `Article 2` (regex on start of line).
- **Splitting**: Each such line is the start of a **section**. Text from that line up to the *next* section start (or end of doc) is **one chunk** — unless it's longer than `max_chunk_chars` (e.g. 1200). If a section is longer, it is split by **paragraphs** (double newline); chunks grow until max size, then a new chunk starts. Short sections stay one chunk.
- **Output**: A list of **Chunk** objects: `chunk_id`, `doc_id`, `doc_title`, `section_label`, `content`, `start_char`, `end_char`. Chunking runs **per document at startup** in `ingestion/chunker.py` → `chunk_document()`.

---

## 8. Where chunks are stored and what metadata they have

- **Where**: Chunks are stored **in memory** only, inside the Orchestrator's **VectorStore** (`retrieval/store.py`). No database; no disk cache of chunks.
- **What's stored**: The VectorStore keeps `_chunks` (list of Chunk objects), `_vectors` (numpy array of embeddings, one per chunk), and `_texts` (chunk content strings). Each **Chunk** has: **chunk_id** (e.g. `nda_acme_vendor::3`), **doc_id**, **doc_title**, **section_label**, **content**, **start_char**, **end_char**. Citations in the UI use this metadata (doc_title, section_label, snippet of content).

---

## 9. What "refined query" means

- Your question can be long or refer to "it" or "that agreement." Vector search works better with a short, keyword-rich string.
- **Refined query** is that short string produced by the **Query agent** (one LLM call with QUERY_SYSTEM). The prompt tells the LLM to output only the refined query, preserve legal terms and numbers, mention the document (e.g. NDA) if relevant, and keep it to 1–2 sentences.
- **Example**: You ask: "If we want to end the NDA, how much notice do we need to give?" The LLM might return: "NDA termination notice period written notice days." That string is what gets **embedded and used for vector search**. Your **original question** is still used by the **Analysis agent** when generating the answer. So: **refined query** = for retrieval only; **original query** = for answering.

That’s ---

## 10. Post-refinement: what happens after the query is refined

Once the **refined query** is set (and optionally augmented with feedback), the rest of the pipeline runs in order.

**Step A — Retrieval (no LLM)**  
The refined query is **embedded** into one vector. That vector is compared to every chunk vector in the store (cosine similarity). **Top_k** chunks (e.g. 8) are kept. If rerank is on, a cross-encoder re-scores (refined_query, chunk text) and the list is re-sorted and trimmed to **rerank_top_n** (e.g. 4). **Output**: `state.retrieval` = list of (Chunk, score). No LLM.

**Step B — Analysis (LLM)**  
**Input**: Your **original question** and the **retrieved chunks** (doc_title, section_label, content for each). The code builds a context string: each chunk as [Excerpt i] doc (Section label): content, then "Question: your question". That is sent to the LLM with ANALYSIS_SYSTEM (answer only from excerpts, cite [Source: doc, Section X]). **Output**: LLM returns the answer text; the code attaches **citations** from chunk metadata. You get the **answer** and the **citations** list in the UI.

**Step C — Risk (LLM)**  
**Input**: The analysis answer and the retrieved chunk texts (truncated). Sent to the LLM with RISK_SYSTEM. **Output**: Bullet list of risks + one-paragraph summary = Risk flags and Risk summary in the console.

**Step D — Guardrail (LLM)**  
**Input**: The full answer and full chunk texts. The LLM checks whether every claim is supported by the excerpts; replies PASS or FAIL and optionally a corrected answer. If FAIL and a correction is given, the code **replaces** the answer with that text. **Output**: Final answer (possibly corrected); console shows a note if something was corrected.

**Step E — Back to you**  
Orchestrator appends (user, your question) and (assistant, final answer) to **conversation_history**, then returns the dict. Console prints: answer, then citations, then risk flags, then risk summary, then guardrail note (if any).

So **post-refinement**: retrieval (embed + search + optional rerank) → analysis (LLM answers from chunks using your **original** question) → risk (LLM adds risks) → guardrail (LLM checks/corrects) → history update → console print.

That's the full flow from start to answer.
