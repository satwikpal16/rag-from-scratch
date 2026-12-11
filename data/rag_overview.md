# Retrieval-Augmented Generation (RAG)

RAG combines a retriever with a large language model. Instead of relying only on what the model memorised
during training, the system fetches relevant documents at query time and places them in the prompt.

## Why RAG?
LLMs have a knowledge cutoff, can hallucinate, and have never seen your private data. RAG addresses all three:
answers are grounded in retrieved text, data can be updated without retraining, and sources can be cited.

## Indexing
Documents are split into chunks, each chunk is converted to an embedding vector, and the vectors are stored in a
vector database. Chunk size and overlap strongly affect retrieval quality.

## Retrieval
The user question is embedded with the same model and compared to stored vectors using cosine similarity.
The top-k most similar chunks are returned.

## Generation
Retrieved chunks are inserted into a prompt template and the LLM writes an answer constrained to that context.

## Advanced techniques
Multi-Query rewrites the question several ways. RAG Fusion merges the result lists with Reciprocal Rank Fusion.
Decomposition splits a complex question into sub-questions. Step-Back asks a more abstract question first.
HyDE embeds a hypothetical answer rather than the question. Routing sends a query to the best data source.
