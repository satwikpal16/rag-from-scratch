# 🔎 RAG From Scratch

A clean, dependency-light implementation of **Retrieval-Augmented Generation (RAG)** in pure Python, with six retrieval strategies: Basic, Multi-Query, RAG-Fusion, Decomposition, Step-Back and HyDE.

Inspired by the freeCodeCamp course *[Learn RAG From Scratch](https://www.youtube.com/watch?v=sVcwVQRHIc8)* by Lance Martin (LangChain). No LangChain or vector-DB dependency: every component (loader, chunker, vector store, retriever, generator) is ~50 lines you can read and modify.

---

## 📚 Theory

### What is RAG?
Large Language Models (LLMs) are powerful but have three limits:

| Problem | Why it happens | How RAG helps |
|---|---|---|
| Stale knowledge | Training has a cutoff date | Fetch fresh documents at query time |
| Hallucination | Model guesses when unsure | Answer is grounded in retrieved text |
| No private data | Model never saw your files | Index your own documents |

**RAG = Retrieval + Augmentation + Generation.** Instead of asking the LLM directly, we first *retrieve* relevant passages from a knowledge base, *augment* the prompt with them, and let the LLM *generate* an answer from that context.

### The pipeline

```
                 ┌───────────── INDEXING (offline) ─────────────┐
 Documents ─► Load ─► Chunk ─► Embed ─► Vector Store (saved to disk)
                                                │
                 ┌───────────── QUERY (online) ─┼───────────────┐
 Question ─► (Query translation) ─► Embed ─► Similarity search ─┘
                                                │ top-k chunks
                                                ▼
                                  Prompt = context + question ─► LLM ─► Answer + citations
```

**1. Indexing**
- *Loading:* read `.txt`, `.md`, `.pdf` files or web pages.
- *Chunking:* split text into overlapping pieces (default 800 chars, 150 overlap). Chunks that are too large dilute meaning; too small lose context. Overlap preserves continuity across boundaries.
- *Embedding:* a model maps each chunk to a vector so that **semantically similar text sits close together** in vector space.
- *Storage:* vectors are L2-normalised and stored in a NumPy matrix, so cosine similarity becomes a simple dot product.

**2. Retrieval**
The question is embedded with the *same* model, scored against every chunk with cosine similarity, and the top-*k* chunks are returned.

**3. Generation**
Retrieved chunks are inserted into a strict prompt: *"Answer using ONLY the context; cite sources; say 'I don't know' otherwise."* This is what reduces hallucination.

### Advanced retrieval (query translation)
A single user question is often a poor search query. These strategies improve recall:

| Strategy | Idea | Best for |
|---|---|---|
| `basic` | Embed the question, take top-k | Simple, direct questions |
| `multi_query` | LLM rewrites the question several ways; union of results | Ambiguous or vaguely-worded questions |
| `fusion` | Multi-query + **Reciprocal Rank Fusion**: `score = Σ 1/(rank + 60)` across result lists | Robust ranking from many query variants |
| `decompose` | Split a complex question into sub-questions, retrieve for each | Multi-part / multi-hop questions |
| `step_back` | Also retrieve for a more abstract version of the question | Questions needing background concepts |
| `hyde` | LLM writes a *hypothetical answer*; embed **that** to search | Short queries whose wording differs from documents |

### Limitations & next steps
- NumPy search is exact but O(n), fine for thousands of chunks; use FAISS/Chroma/pgvector for millions.
- Not covered here (but in the course): query routing, query construction (text-to-metadata filters), RAPTOR, ColBERT, CRAG and Adaptive/Self-RAG.
- Add re-ranking (cross-encoder) and evaluation (RAGAS) for production quality.

---

## 🗂️ Project structure

```
rag-from-scratch/
├── main.py              # CLI: ingest / ask / chat
├── rag/
│   ├── config.py        # settings via env vars
│   ├── llm.py           # chat + embeddings (OpenAI-compatible)
│   ├── loaders.py       # txt, md, pdf, URL
│   ├── chunking.py      # recursive overlapping splitter
│   ├── vectorstore.py   # persistent NumPy vector store
│   ├── strategies.py    # basic, multi-query, fusion, decompose, step-back, HyDE
│   └── pipeline.py      # retrieval + grounded generation
├── data/rag_overview.md # sample document
└── tests/test_rag.py    # offline unit tests (mocked LLM)
```

## 🚀 Quick start

```bash
git clone <your-repo-url> && cd rag-from-scratch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then paste your OPENAI_API_KEY
```

**Index your documents**
```bash
python main.py ingest data/                       # a folder or single file
python main.py ingest https://example.com/page --append   # add a web page
```

**Ask questions**
```bash
python main.py ask "Why does RAG reduce hallucinations?"
python main.py ask "How does RAG Fusion differ from Multi-Query?" --strategy fusion
python main.py chat --strategy hyde               # interactive mode
```

**Run tests (no API key needed)**
```bash
pytest -q
```

### Free option: Google Gemini
Get a free key at aistudio.google.com/apikey, then set in `.env`:

```
OPENAI_API_KEY=your-gemini-key-here
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
CHAT_MODEL=gemini-3.8-flash
EMBED_MODEL=gemini-embedding-001
```

### Free / local models
Any OpenAI-compatible server works. For example with [Ollama](https://ollama.com):
```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
# .env
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
CHAT_MODEL=llama3.2
EMBED_MODEL=nomic-embed-text
```
> If you change the embedding model, re-run `ingest` (without `--append`) so vectors stay consistent.

## ⚙️ Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CHAT_MODEL` | `gpt-4o-mini` | LLM for answers and query rewriting |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunking (characters) |
| `TOP_K` | `4` | Chunks passed to the LLM |
| `INDEX_DIR` | `index_store` | Where the index is saved |

## 🧪 Use it as a library
```python
from rag.vectorstore import VectorStore
from rag.pipeline import RAGPipeline

rag = RAGPipeline(VectorStore.load(), strategy="fusion")
result = rag.ask("What is HyDE?")
print(result.answer, [s["source"] for s in result.sources])
```

## 🙏 Credits
Concepts from *Learn RAG From Scratch* by Lance Martin ([freeCodeCamp](https://www.youtube.com/watch?v=sVcwVQRHIc8)). Code in this repo is an independent implementation.

## 📄 License
MIT
