"""
assistant.py

Standalone entry point for answering a question: retrieves relevant
knowledge-base context via pgvector, then runs it through the ITI
Assistant agent.
"""

from app.agent.agent import build_agent
from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever


class Assistant:
    def __init__(self):
        self._agent = build_agent()

    def retrieve_context(self, question: str, top_k: int = 3) -> str:
        query_vec = get_embedding_provider().embed_query(question)

        with get_session() as session:
            results = PgVectorRetriever(session).search(query_vec, top_k=top_k)

        if not results:
            return ""

        return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)

    def answer(self, question: str) -> str:
        context = self.retrieve_context(question)

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        response = self._agent.invoke({"messages": [{"role": "user", "content": content}]})
        return response["messages"][-1].content
