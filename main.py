"""CLI:  python main.py ingest <path|url>   |   python main.py ask "question" [--strategy fusion]
        python main.py chat"""
import argparse
from rag import config
from rag.loaders import load_path, load_url
from rag.chunking import chunk_documents
from rag.vectorstore import VectorStore
from rag.pipeline import RAGPipeline
from rag.strategies import STRATEGIES


def cmd_ingest(a):
    docs = load_url(a.target) if a.target.startswith("http") else load_path(a.target)
    chunks = chunk_documents(docs)
    try:
        store = VectorStore.load(a.index) if a.append else VectorStore()
    except FileNotFoundError:
        store = VectorStore()
    store.add(chunks)
    store.save(a.index)
    print(f"Indexed {len(docs)} document(s) -> {len(chunks)} chunks saved to '{a.index}'.")


def _print(res, show):
    print("\n" + res.answer)
    if show:
        print("\nSources:")
        for i, s in enumerate(res.sources, 1):
            print(f"  [{i}] {s['source']} (chunk {s['chunk_id']})")


def cmd_ask(a):
    res = RAGPipeline(VectorStore.load(a.index), a.strategy, a.k).ask(a.question)
    _print(res, True)


def cmd_chat(a):
    rag = RAGPipeline(VectorStore.load(a.index), a.strategy, a.k)
    print(f"RAG chat [{a.strategy}] - type 'exit' to quit.")
    while (q := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
        if q:
            _print(rag.ask(q), True)


def main():
    p = argparse.ArgumentParser(description="RAG From Scratch")
    p.add_argument("--index", default=config.INDEX_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest"); s.add_argument("target"); s.add_argument("--append", action="store_true")
    s.set_defaults(fn=cmd_ingest)
    for name, fn in (("ask", cmd_ask), ("chat", cmd_chat)):
        s = sub.add_parser(name)
        if name == "ask":
            s.add_argument("question")
        s.add_argument("--strategy", choices=list(STRATEGIES), default="basic")
        s.add_argument("--k", type=int, default=config.TOP_K)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
