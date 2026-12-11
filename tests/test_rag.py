"""Offline tests: the LLM/embedding layer is mocked, so no API key is needed."""
import hashlib
import numpy as np
import pytest
from rag import llm, chunking, strategies
from rag.vectorstore import VectorStore
from rag.pipeline import RAGPipeline


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(64, dtype=np.float32)
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v / max(np.linalg.norm(v), 1e-9))
    return np.array(out)


@pytest.fixture(autouse=True)
def mock_llm(monkeypatch):
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "chat", lambda prompt, **kw: "line one\nline two" if "rewrite" in prompt.lower()
                        or "sub-question" in prompt.lower() else "mock answer [1]")


def make_store():
    s = VectorStore()
    s.add([{"text": "cats purr and sleep", "source": "a", "chunk_id": 0},
           {"text": "python is a programming language", "source": "b", "chunk_id": 0},
           {"text": "vector databases store embeddings", "source": "c", "chunk_id": 0}])
    return s


def test_chunking_overlap_and_size():
    chunks = chunking.chunk_text("word " * 500, size=200, overlap=20)
    assert len(chunks) > 5 and all(len(c) <= 230 for c in chunks)


def test_retrieval_finds_relevant():
    top = make_store().search("embeddings in vector databases", k=1)[0][0]
    assert top["source"] == "c"


def test_rrf_prefers_consistent_docs():
    a, b, c = ({"source": s, "chunk_id": 0} for s in "abc")
    fused = strategies.reciprocal_rank_fusion([[a, b], [a, c], [b, a]])
    assert fused[0]["source"] == "a"


def test_save_load_roundtrip(tmp_path):
    s = make_store(); s.save(str(tmp_path))
    assert len(VectorStore.load(str(tmp_path)).records) == 3


@pytest.mark.parametrize("name", list(strategies.STRATEGIES))
def test_every_strategy_runs(name):
    res = RAGPipeline(make_store(), name, k=2).ask("what stores embeddings?")
    assert res.answer and res.sources
