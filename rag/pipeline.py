"""STEP 3 - Generation: stuff retrieved context into a grounded prompt."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
from . import llm, config
from .strategies import STRATEGIES
from .vectorstore import VectorStore

PROMPT = """Answer the question using ONLY the context below. Cite sources like [1], [2].
If the context does not contain the answer, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RAGResult:
    answer: str
    sources: List[Dict]


class RAGPipeline:
    def __init__(self, store: VectorStore, strategy: str = "basic", k: int = config.TOP_K):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from {list(STRATEGIES)}")
        self.store, self.strategy, self.k = store, strategy, k

    def ask(self, question: str) -> RAGResult:
        docs = STRATEGIES[self.strategy](question, self.store, self.k)
        context = "\n\n".join(f"[{i+1}] ({d['source']})\n{d['text']}" for i, d in enumerate(docs))
        answer = llm.chat(PROMPT.format(context=context, question=question))
        return RAGResult(answer=answer, sources=docs)
