import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from app.agent.llm import get_llm_client
from app.contracts.llm import Message
from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.ingestion.pipeline import ingest_directory
from app.rag.retrieval.pgvector import PgVectorRetriever

KB_DIR = Path(__file__).resolve().parent / "data" / "kb_sources"

SYSTEM_PROMPT = (
    "You are a support assistant for ITI's scholarship program. "
    "Answer ONLY using the context provided below. "
    "If the context doesn't contain the answer, say you don't know and that "
    "the question should be escalated to a human. Respond in the same "
    "language as the question."
)


def answer_question(question: str) -> str:
    query_vec = get_embedding_provider().embed_query(question)

    with get_session() as session:
        results = PgVectorRetriever(session).search(query_vec, top_k=3)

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
    return get_llm_client().chat(messages)


def main() -> None:
    print("Ingesting knowledge base from", KB_DIR)
    ingest_directory(KB_DIR)

    question = sys.argv[1] if len(sys.argv) > 1 else "متى يبدأ التقديم؟"
    print(f"\nQuestion: {question}\n")
    print("Answer:", answer_question(question))


if __name__ == "__main__":
    main()
