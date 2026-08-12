"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.
"""

import logging

from app.agent.agent import build_agent
from app.agent.llm import get_llm
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.core.config import get_settings
from app.core.container import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever

logger = logging.getLogger(__name__)

# Shown when the model emits a tool call the provider rejects. Providers such
# as Groq validate tool arguments server-side and return 400 before the tool
# ever runs, so this cannot be prevented tool-side — it has to degrade into a
# reply rather than take the process down.
_TOOL_CALL_FAILED_MESSAGE = (
    "Sorry, something went wrong while processing that request. "
    "Could you please repeat the details you just sent?"
)


class ITI_Assistant:
    def __init__(self):
        self.settings = get_settings()
        self._agent = build_agent()
        self._rag_gate_llm = get_llm(self.settings.rag_gate_model_name or self.settings.llm_model)

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve_context(self, question: str) -> str:
        top_k = self.settings.top_k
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

        try:
            response = await self._agent.ainvoke(
                {"messages": [{"role": "user", "content": content}]},
                config={"configurable": {"thread_id": session_id}},
            )
        except Exception:
            logger.exception("Agent invocation failed for session %s", session_id)
            return _TOOL_CALL_FAILED_MESSAGE

        return response["messages"][-1].content
