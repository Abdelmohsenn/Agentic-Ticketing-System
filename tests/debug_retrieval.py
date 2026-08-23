"""
debug_retrieval.py

Prints what retrieval alone returns for a question, with no LLM call, so
retrieval quality (chunking/embedding/filtering) can be judged separately
from generation quality (the LLM's ability to answer from that context).

Usage:
    python tests/debug_retrieval.py                       # interactive loop
    python tests/debug_retrieval.py "your question here"  # single question

Not a pytest test — the filename does not match `test_*.py`, so pytest will
not collect it.
"""

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever
from main import _detect_section_filter, _detect_track_filter


async def show_retrieval(question: str) -> None:
    query_vec = await get_embedding_provider().embed_query(question)

    async with get_container().session() as session:
        retriever = PgVectorRetriever(session)
        track_filter = await _detect_track_filter(retriever, question)
        section = _detect_section_filter(question)

        filters = dict(track_filter) if track_filter else {}
        if section:
            filters["section"] = section

        # TOP_K from .env, same as every other caller. This used to be
        # `5 if section else 32`, which meant the script you reach for to
        # check retrieval was the one caller not showing you what the app does.
        top_k = get_settings().top_k
        results = await retriever.search_hybrid(query_vec, question, top_k=top_k, filters=filters or None)

    print(f"\nQuestion: {question}")
    print(
        f"track_filter={track_filter}  section_filter={section}  top_k={top_k}  hits={len(results)}"
    )

    if not results:
        print("No results.")
        return

    for i, r in enumerate(results, 1):
        print(
            f"\n--- #{i}  score={r.score:.3f}  "
            f"track={r.metadata.get('track')}  section={r.metadata.get('section')} ---"
        )
        print(r.content)


async def main() -> None:
    try:
        if len(sys.argv) > 1:
            await show_retrieval(" ".join(sys.argv[1:]))
            return

        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not question:
                continue

            await show_retrieval(question)
    finally:
        await get_container().dispose()


if __name__ == "__main__":
    asyncio.run(main())
