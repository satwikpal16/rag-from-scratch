"""STEP 1c - A tiny persistent vector store (NumPy cosine similarity)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from . import config, llm


class VectorStore:
    def __init__(self, vectors: np.ndarray | None = None, records: List[Dict] | None = None):
        self.vectors = vectors if vectors is not None else np.zeros((0, 0), dtype=np.float32)
        self.records = records or []

    def add(self, chunks: List[Dict]) -> None:
        new = llm.embed([c["text"] for c in chunks])
        self.vectors = new if self.vectors.size == 0 else np.vstack([self.vectors, new])
        self.records.extend(chunks)

    def search_by_vector(self, qvec: np.ndarray, k: int) -> List[Tuple[Dict, float]]:
        if not self.records:
            return []
        scores = self.vectors @ qvec  # vectors are normalised -> dot == cosine
        top = np.argsort(-scores)[:k]
        return [(self.records[i], float(scores[i])) for i in top]

    def search(self, query: str, k: int = config.TOP_K) -> List[Tuple[Dict, float]]:
        return self.search_by_vector(llm.embed([query])[0], k)

    def save(self, directory: str = config.INDEX_DIR) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "records.json").write_text(json.dumps(self.records), encoding="utf-8")

    @classmethod
    def load(cls, directory: str = config.INDEX_DIR) -> "VectorStore":
        d = Path(directory)
        if not (d / "vectors.npy").exists():
            raise FileNotFoundError(f"No index at '{directory}'. Run: python main.py ingest <path>")
        return cls(np.load(d / "vectors.npy"), json.loads((d / "records.json").read_text(encoding="utf-8")))
