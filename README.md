# Advanced RAG Pipeline (LlamaIndex + Groq)

A small, fully-commented learning project that builds **three Retrieval-Augmented
Generation (RAG) pipelines** over a PDF and compares how they assemble context
for the LLM. The answering LLM is **Groq `openai/gpt-oss-120b`**; embeddings run
**locally** with `BAAI/bge-small-en-v1.5`.

> Adapted from DeepLearning.AI's *"Building and Evaluating Advanced RAG
> Applications"* (Lesson 1), rewritten as a single readable script with the
> hidden helper functions inlined and the LLM switched from OpenAI to Groq.

---

## What is RAG? (a 10-second mental model)

An LLM only knows what it was trained on. RAG lets it answer **from your own
documents** by searching them at question-time and pasting the relevant pieces
into the prompt.

> **Data-Engineering analogy:** RAG is a *query-time JOIN* — join the question to
> the most relevant rows (chunks) of your corpus, then feed them to the model.

The universal RAG shape — every pipeline here is a variation of it:

```mermaid
flowchart LR
    Q[Question] --> CH[Chunk<br/>split text]
    CH --> EM[Embed<br/>text to vectors]
    EM --> RT[Retrieve<br/>similarity search]
    RT --> GE[Generate<br/>LLM writes answer]
    GE --> A[Answer]
```

```
QUESTION ─▶ CHUNK ─▶ EMBED ─▶ RETRIEVE ─▶ GENERATE ─▶ ANSWER
            (split)  (vectors) (search)    (Groq LLM)
```

Pipelines **A, B, C** differ **only** in the *Chunk* and *Retrieve* boxes.
Embedding (local `bge-small`) and Generation (Groq) are identical in all three.

---

## Files in this folder

| File | What it is |
| --- | --- |
| `advanced_rag_pipeline.py` | The main, fully-commented pipeline (run this) |
| `make_sample_pdf.py` | Generates the sample source PDF (original placeholder text) |
| `eBook-How-to-Build-a-Career-in-AI.pdf` | The document the pipelines read |
| `L1-Advanced_RAG_Pipeline.py` | Original notebook export (kept for reference) |
| `.env` | Holds `GROQ_API_KEY` (you create this) |
| `sentence_index/`, `merging_index/` | Auto-created caches of the built indexes |

---

## Setup

```powershell
# 1. Install dependencies (big download: torch + the local models)
python -m pip install "llama-index==0.9.48" trulens-eval openai python-dotenv pypdf torch sentence-transformers

# 2. Create a .env file in this folder containing your Groq key:
#    GROQ_API_KEY=gsk_...

# 3. (Only if the PDF is missing) generate the sample document:
python make_sample_pdf.py
```

### Run

```powershell
cd D:\Learning\RAG
python advanced_rag_pipeline.py
```

The **first run downloads two models** (cached afterwards, so later runs are fast):

| Model | Used by | Size |
| --- | --- | --- |
| `bge-small-en-v1.5` (embedder) | All pipelines | ~133 MB |
| `bge-reranker-base` (reranker) | Pipelines B & C | ~1.1 GB |

---

## Why Groq works as a drop-in for OpenAI

Groq exposes an **OpenAI-compatible API** — same request format, same endpoints.
Every library here is built on the OpenAI SDK, so we just point that SDK at
Groq's URL + key, and both the LLM **and** the evaluator route to Groq.

> **DE analogy:** like changing one JDBC connection string + credentials and
> having every model repoint to the new warehouse — no model edits needed.

Two consequences worth remembering:
- Use LlamaIndex's `OpenAILike` (not `OpenAI`) — it accepts unknown model names
  like `openai/gpt-oss-120b` instead of rejecting them.
- Embeddings stay **local**, because Groq serves chat LLMs only, not embeddings.

---

## Stage 0 — Shared setup (runs once, before A/B/C)

```mermaid
flowchart TD
    C[configure_groq<br/>point OpenAI SDK at Groq] --> D[load_documents<br/>PDF to one Document]
    D --> E[load_eval_questions]
    E --> F[llm = OpenAILike gpt-oss-120b @ Groq<br/>embed = local bge-small]
    F --> G[feeds the SAME document + llm into A, B, C]
```

---

## Pipeline A — Basic RAG (the baseline)

Simplest possible: big chunks, plain vector search.

```mermaid
flowchart TD
    D[Document] --> CH[Split into ~1024-token chunks]
    CH --> EM[Embed each chunk to vector store]
    Q[Question] --> QE[Embed question]
    EM --> RT[Vector search: top-k closest chunks]
    QE --> RT
    RT --> LLM[Groq LLM reads chunks + question]
    LLM --> A[Answer]
```

```
Document ─▶ split ~1024-token chunks ─▶ embed ─▶ vector store
Question ─▶ embed ─▶ vector search (top-k) ─▶ Groq LLM ─▶ ANSWER
```

**Idea:** big chunks give decent context but fuzzy matching. This is the
baseline that B and C try to beat.

---

## Pipeline B — Sentence-Window Retrieval

Match on single sentences (precise), but answer with a *window* of neighbors
(rich context).

```mermaid
flowchart TD
    D[Document] --> S[Split into single SENTENCES<br/>each stores 3-before + 3-after as window metadata]
    S --> EM[Embed each SENTENCE to vector store]
    Q[Question] --> RT[Vector search: top-6 matching sentences]
    EM --> RT
    RT --> P1[Post-process 1: MetadataReplacement<br/>swap each sentence for its WINDOW]
    P1 --> P2[Post-process 2: Rerank<br/>re-score, keep best 2]
    P2 --> LLM[Groq LLM]
    LLM --> A[Answer]
```

```
Document ─▶ split into SENTENCES (store neighbor "window") ─▶ embed sentences
Question ─▶ search top-6 sentences
         ─▶ POST: swap sentence -> its window (context)
         ─▶ POST: rerank, keep best 2 (precision)
         ─▶ Groq LLM ─▶ ANSWER
```

**Idea:** precise matching on tiny units, but the LLM still sees surrounding
context. Best of both worlds.

---

## Pipeline C — Auto-Merging Retrieval

Build a tree of chunk sizes; search the tiny leaves, but merge sibling leaves
back into their parent when enough are hit.

```mermaid
flowchart TD
    D[Document] --> T[Build TREE of chunks: 2048 / 512 / 128 tokens]
    T --> EM[Embed only the LEAF 128-token chunks]
    Q[Question] --> RT[Vector search: top-12 leaf chunks]
    EM --> RT
    RT --> MG[AutoMergingRetriever:<br/>many leaves share a parent? replace with the PARENT chunk]
    MG --> RR[Rerank: keep best 6]
    RR --> LLM[Groq LLM]
    LLM --> A[Answer]
```

```
                 parent (2048)
                ┌────┴────┐
              child     child   (512)
             ┌──┴──┐
           leaf  leaf            (128)  ← only LEAVES are embedded

Question ─▶ search top-12 leaves
         ─▶ MERGE sibling leaves up into their parent  (the "Merging N nodes" logs)
         ─▶ rerank, keep best 6
         ─▶ Groq LLM ─▶ ANSWER
```

**Idea:** precise matching on leaves, but hand the LLM a single coherent parent
block instead of scattered fragments.

---

## Stage D — Evaluation (TruLens) — *currently skipped*

Scores each pipeline's answer on the **RAG Triad** using an LLM-as-judge, then
ranks A vs B vs C.

```mermaid
flowchart TD
    IO[For each question -> answer + retrieved context] --> CR[Context Relevance<br/>were retrieved chunks on-topic?]
    IO --> GR[Groundedness<br/>is answer backed by chunks?]
    IO --> AR[Answer Relevance<br/>does answer address the question?]
    CR --> LB[Leaderboard: compare A vs B vs C]
    GR --> LB
    AR --> LB
```

> **Why skipped:** the installed TruLens **v1.x** isn't API-compatible with the
> old **llama-index 0.9.x** this script uses, so the script detects the failure
> and skips scoring instead of crashing. The three pipelines still run and print
> their answers. The *concept* is unchanged — this is how you'd numerically
> prove that B/C beat A.

---

## One-line summary

| Pipeline | Embeds… | Special retrieval trick | Goal |
| --- | --- | --- | --- |
| **A** Basic | big chunks | none | baseline to beat |
| **B** Sentence-Window | single sentences | swap match → neighbor window, then rerank | precise match + rich context |
| **C** Auto-Merging | tiny leaf chunks | merge siblings → parent, then rerank | precise match + coherent block |
| **D** Eval | — | RAG-Triad scoring | prove which won |

**Mental model:** A, B, and C all answer the *same* question — they just feed the
LLM *differently-assembled* context. "How is the context assembled" is the entire
subject of advanced RAG.

---

## Glossary (plain English + DE analogy)

| Term | Plain English | DE analogy |
| --- | --- | --- |
| **LLM** | The model that writes the answer (`gpt-oss-120b`) | The transformation engine |
| **LlamaIndex** | Framework that builds the RAG plumbing | dbt/Airflow, but for RAG |
| **Groq** | Fast LLM host; OpenAI-API-compatible | A warehouse you connect to by URL+key |
| **Embedding** | Numbers capturing a chunk's meaning | A feature/hash where distance = similarity |
| **Vector store** | DB that finds nearest vectors fast | A table indexed for "find similar" |
| **Chunk / Node** | A slice of the document (+ metadata) | A partition of a big table |
| **Query engine** | Retrieve → generate, end to end | The DAG for one query |
| **Reranker** | Slow, accurate re-sort of top candidates | Cheap filter, then precise re-sort |
| **RAG Triad** | Context/Answer Relevance + Groundedness | Three data-quality assertions on output |
