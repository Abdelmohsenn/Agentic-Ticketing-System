"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.
"""

from app.agent.agent import build_agent
from app.agent.llm import get_llm
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.core.config import settings
from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever


class ITI_Assistant:
    def __init__(self):
        self._agent = build_agent()
        self._rag_gate_llm = get_llm(settings.rag_gate_model_name)

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    def retrieve_context(self, question: str, top_k: int = 3) -> str:
        query_vec = get_embedding_provider().embed_query(question)

        with get_session() as session:
            results = PgVectorRetriever(session).search(query_vec, top_k=top_k)

        if not results:
            return ""

        return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)

    def answer(self, question: str) -> str:
        context = self.retrieve_context(question) if self.needs_retrieval(question) else ""
        print(f"Boolean is {self.needs_retrieval(question)} \n Retrieved context:\n{context}\n")  # Debugging output
        

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        response = self._agent.invoke({"messages": [{"role": "user", "content": content}]})
        return response["messages"][-1].content
