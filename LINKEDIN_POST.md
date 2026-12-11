🚀 Just built RAG from scratch, no LangChain, no vector DB, just Python + NumPy!

After watching Lance Martin's "Learn RAG From Scratch" (freeCodeCamp), I wanted to truly understand what happens under the hood, so I implemented the whole pipeline myself.

🔹 Indexing: load → chunk (with overlap) → embed → store
🔹 Retrieval: cosine similarity over normalised vectors
🔹 Generation: grounded prompts with source citations & "I don't know" fallback

And 6 retrieval strategies:
✅ Basic
✅ Multi-Query
✅ RAG-Fusion (Reciprocal Rank Fusion)
✅ Query Decomposition
✅ Step-Back prompting
✅ HyDE

Also included: CLI + chat mode, PDF/web ingestion, Ollama support for free local models, and offline unit tests.

Biggest takeaway: retrieval quality matters more than the LLM. Rewriting the query (Multi-Query / HyDE) often beats just bumping up top-k.

📂 Code + full theory README: <GitHub link>
🎥 Course: https://www.youtube.com/watch?v=sVcwVQRHIc8

#RAG #LLM #GenerativeAI #Python #MachineLearning #LangChain #AIEngineering #OpenSource
