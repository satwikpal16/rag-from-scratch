"""STEP 1a - Load raw documents (txt, md, pdf, web pages)."""
from __future__ import annotations
from pathlib import Path
from typing import List, Dict
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


def load_path(path: str) -> List[Dict]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    docs = []
    for f in files:
        ext = f.suffix.lower()
        if ext in {".txt", ".md"}:
            text = f.read_text(encoding="utf-8", errors="ignore")
        elif ext == ".pdf":
            text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(f)).pages)
        else:
            continue
        if text.strip():
            docs.append({"text": text, "source": str(f)})
    return docs


def load_url(url: str) -> List[Dict]:
    html = requests.get(url, timeout=30, headers={"User-Agent": "rag-from-scratch"}).text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return [{"text": text, "source": url}]
