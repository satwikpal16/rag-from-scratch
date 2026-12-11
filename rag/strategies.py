"""STEP 2 - Retrieval strategies (query translation), as covered in the course.

Each strategy returns a list of unique chunk records to feed the generator.
"""
from __future__ import annotations
from collections import defaultdict
from typing import List, Dict, Callable
from . import llm, config
from .vectorstore import VectorStore


def _lines(text: str) -> List[str]:
    return [l.strip(" -*\t0123456789.)") for l in text.splitlines() if l.strip()]


def _unique(records: List[Dict]) -> List[Dict]:
    seen, out = set(), []
    for r in records:
        key = (r["source"], r["chunk_id"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


# 1) Basic ---------------------------------------------------------------
def basic(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    return [r for r, _ in store.search(q, k)]


# 2) Multi-Query: rewrite the question from several perspectives --------
def generate_queries(q: str, n: int = 4) -> List[str]:
    out = llm.chat(
        f"Generate {n} different rewrites of the question below to retrieve relevant "
        f"documents from a vector database. One per line, no numbering.\n\nQuestion: {q}",
        temperature=0.7,
    )
    return _lines(out)[:n]


def multi_query(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    recs = []
    for query in [q] + generate_queries(q):
        recs.extend(r for r, _ in store.search(query, k))
    return _unique(recs)


# 3) RAG-Fusion: multi-query + Reciprocal Rank Fusion --------------------
def reciprocal_rank_fusion(ranked_lists: List[List[Dict]], c: int = 60) -> List[Dict]:
    scores, lookup = defaultdict(float), {}
    for ranking in ranked_lists:
        for rank, r in enumerate(ranking):
            key = (r["source"], r["chunk_id"])
            scores[key] += 1.0 / (rank + c)
            lookup[key] = r
    return [lookup[k] for k, _ in sorted(scores.items(), key=lambda x: -x[1])]


def rag_fusion(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    lists = [[r for r, _ in store.search(query, k * 2)] for query in [q] + generate_queries(q)]
    return reciprocal_rank_fusion(lists)[:k]


# 4) Decomposition: break into sub-questions, answer recursively ---------
def decompose(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    subs = _lines(llm.chat(
        "Break the question into 2-3 simpler sub-questions that can be answered independently. "
        f"One per line, no numbering.\n\nQuestion: {q}", temperature=0.3))[:3]
    recs = []
    for s in subs:
        recs.extend(r for r, _ in store.search(s, max(2, k // 2)))
    return _unique(recs)


# 5) Step-Back: also retrieve for a more abstract version of the question
def step_back(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    abstract = llm.chat(
        "Rewrite the question as a more general, higher-level 'step-back' question that "
        f"captures the underlying concept. Return only the question.\n\nQuestion: {q}")
    recs = [r for r, _ in store.search(q, k)] + [r for r, _ in store.search(abstract, k)]
    return _unique(recs)


# 6) HyDE: embed a hypothetical answer instead of the question -----------
def hyde(q: str, store: VectorStore, k: int = config.TOP_K) -> List[Dict]:
    fake = llm.chat(f"Write a short, plausible passage that answers this question.\n\nQuestion: {q}",
                    temperature=0.5)
    return [r for r, _ in store.search(fake, k)]


STRATEGIES: Dict[str, Callable] = {
    "basic": basic,
    "multi_query": multi_query,
    "fusion": rag_fusion,
    "decompose": decompose,
    "step_back": step_back,
    "hyde": hyde,
}
