"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.
"""

from app.agent.agent import build_agent
from app.agent.llm import get_llm
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.core.config import get_settings
from app.core.container import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever


class ITI_Assistant:
    def __init__(self):
        settings = get_settings()
        self._agent = build_agent()
        self._rag_gate_llm = get_llm(settings.rag_gate_model_name or settings.llm_model)

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve_context(self, question: str, top_k: int = 3) -> str:
        query_vec = await get_embedding_provider().embed_query(question)

        async for session in get_session():
            results = await PgVectorRetriever(session).search(query_vec, top_k=top_k)

        if not results:
            return ""

        return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)

    async def answer(self, question: str, session_id: str) -> str:
        needs = self.needs_retrieval(question)
        context = await self.retrieve_context(question) if needs else ""
        print(f"Boolean is {needs} \n Retrieved context:\n{context}\n")  # Debugging output

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        response = await self._agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={"configurable": {"thread_id": session_id}},
        )
        return response["messages"][-1].content
