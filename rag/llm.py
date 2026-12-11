"""Thin wrapper around an OpenAI-compatible client (chat + embeddings)."""
from __future__ import annotations
from typing import List
import numpy as np
from openai import OpenAI
from . import config

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # reads OPENAI_API_KEY / OPENAI_BASE_URL from env
    return _client


def chat(prompt: str, system: str = "You are a helpful assistant.", temperature: float = 0.0) -> str:
    resp = client().chat.completions.create(
        model=config.CHAT_MODEL,
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def embed(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """Return L2-normalised embeddings, shape (n, dim)."""
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client().embeddings.create(model=config.EMBED_MODEL, input=batch)
        vectors.extend(d.embedding for d in resp.data)
    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)
