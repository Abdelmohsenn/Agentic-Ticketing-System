"""
debug_retrieval.py

Prints what retrieval alone returns for a question, with no LLM call, so
retrieval quality (chunking/embedding/filtering) can be judged separately
from generation quality (the LLM's ability to answer from that context).

Usage:
    python tests/debug_retrieval.py                      # interactive loop
    python tests/debug_retrieval.py "your question here"  # single question
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever

from main import _detect_section_filter, _detect_track_filter


def show_retrieval(question: str) -> None:
    query_vec = get_embedding_provider().embed_query(question)

    with get_session() as session:
        retriever = PgVectorRetriever(session)
        track_filter = _detect_track_filter(retriever, question)
        section = _detect_section_filter(question)

        filters = dict(track_filter) if track_filter else {}
        if section:
            filters["section"] = section

        top_k = 5 if section else 32
        results = retriever.search(query_vec, top_k=top_k, filters=filters or None)

    print(f"\nQuestion: {question}")
    print(f"track_filter={track_filter}  section_filter={section}  top_k={top_k}  hits={len(results)}")

    if not results:
        print("No results.")
        return

    for i, r in enumerate(results, 1):
        print(f"\n--- #{i}  score={r.score:.3f}  track={r.metadata.get('track')}  section={r.metadata.get('section')} ---")
        print(r.content)


def main() -> None:
    if len(sys.argv) > 1:
        show_retrieval(" ".join(sys.argv[1:]))
        return

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue

        show_retrieval(question)


if __name__ == "__main__":
    main()
