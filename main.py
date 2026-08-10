import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from app.agent.llm import get_llm
from app.agent.prompts.system import SYSTEM_PROMPT
from app.contracts.llm import Message
from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.ingestion.pipeline import ingest_directory
from app.rag.retrieval.pgvector import PgVectorRetriever

KB_DIR = Path(__file__).resolve().parent / "data" / "kb_sources"


async def answer_question(question: str) -> str:
    query_vec = await get_embedding_provider().embed_query(question)

    async with get_container().session() as session:
        results = await PgVectorRetriever(session).search(query_vec, top_k=32)

    if not results:
        return "No relevant context found in the knowledge base."

    context = "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)
    print("--- Retrieved context ---")
    for r in results:
        print(f"  {r.score:.3f} | {r.metadata.get('title')} | {r.content[:80]}")
    print("-------------------------")

    messages = [
        Message(role="system", content=f"{SYSTEM_PROMPT}\n\nContext:\n{context}"),
        Message(role="user", content=question),
    ]
    response = await get_llm().ainvoke([(m.role, m.content) for m in messages])
    return response.content


async def main() -> None:
    print("Ingesting knowledge base from", KB_DIR)
    await ingest_directory(KB_DIR)

    question = sys.argv[1] if len(sys.argv) > 1 else input("\nQuestion: ").strip()
    print(f"\nQuestion: {question}\n")
    print("Answer:", await answer_question(question))

    await get_container().dispose()


if __name__ == "__main__":
    asyncio.run(main())
