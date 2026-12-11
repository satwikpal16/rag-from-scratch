"""STEP 1b - Split documents into overlapping chunks.

Recursive-style splitter: prefer paragraph, then sentence, then word boundaries.
"""
from __future__ import annotations
from typing import List, Dict
from . import config

_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, seps: List[str]) -> List[str]:
    if len(text) <= size:
        return [text]
    if not seps:  # hard cut
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces = text.split(sep)
    out, buf = [], ""
    for piece in pieces:
        candidate = f"{buf}{sep}{piece}" if buf else piece
        if len(candidate) <= size:
            buf = candidate
        else:
            if buf:
                out.append(buf)
            if len(piece) > size:
                out.extend(_split(piece, size, rest))
                buf = ""
            else:
                buf = piece
    if buf:
        out.append(buf)
    return out


def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> List[str]:
    base = [c.strip() for c in _split(text, size, _SEPARATORS) if c.strip()]
    if overlap <= 0 or len(base) < 2:
        return base
    chunks = [base[0]]
    for prev, cur in zip(base, base[1:]):
        chunks.append(prev[-overlap:] + " " + cur)  # carry context across boundaries
    return chunks


def chunk_documents(docs: List[Dict], **kw) -> List[Dict]:
    out = []
    for d in docs:
        for i, c in enumerate(chunk_text(d["text"], **kw)):
            out.append({"text": c, "source": d["source"], "chunk_id": i})
    return out
