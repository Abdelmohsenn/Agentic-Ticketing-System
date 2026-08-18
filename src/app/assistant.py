"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.
"""

import logging
from collections import defaultdict, deque

from app.agent.agent import build_agent
from app.agent.llm import get_llm
from app.agent.prompts.mail_service_flow_loader import MAIL_SERVICE_FLOW_PROMPT
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.agent.query_rewrite import rewrite_query
from app.core.config import get_settings
from app.core.container import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever
from app.rag.retrieval.question_routing import detect_section_filter, detect_track_filter

logger = logging.getLogger(__name__)

_HISTORY_MAXLEN = 4

_NO_KB_CONTEXT = "(no relevant knowledge base content found)"

_MAIL_CHANNEL_SYSTEM = (
    "You are the ITI email channel assistant. Each user message contains "
    "complete instructions and context for one incoming email. Follow them "
    "exactly. Use tools when the instructions say to. Your final reply must "
    "be plain-text email body only — no Subject line, no markdown, no tool names."
)

# Shown when the model emits a tool call the provider rejects. Providers such
# as Groq validate tool arguments server-side and return 400 before the tool
# ever runs, so this cannot be prevented tool-side — it has to degrade into a
# reply rather than take the process down.
_TOOL_CALL_FAILED_MESSAGE = (
    "Sorry, something went wrong while processing that request. "
    "Could you please repeat the details you just sent?"
)


class ITI_Assistant:
    def __init__(self, is_mail: bool = False):
        self.settings = get_settings()
        self.is_mail = is_mail
        self._agent = build_agent(
            system_prompt=_MAIL_CHANNEL_SYSTEM if is_mail else None
        )
        self._rag_gate_llm = get_llm(self.settings.rag_gate_model_name or self.settings.llm_model)
        self._history: dict[str, deque[tuple[str, str]]] = defaultdict(
            lambda: deque(maxlen=_HISTORY_MAXLEN)
        )

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve_context(self, question: str) -> str:
        top_k = self.settings.top_k
        query_vec = await get_embedding_provider().embed_query(question)

        # Hybrid rather than pure cosine: a literal phrase like "Fundamental
        # Courses" still ranks under ts_rank inside a long chunk where the
        # embedding has averaged it away. The raw question goes to the keyword
        # half, the vector to the dense half, and the two are fused by rank.
        #
        # Scoped by track and section where the question names one. Every chunk
        # carries the same four-line header, so sections from unrelated tracks
        # score within a few hundredths of the right ones and crowd them out —
        # filtering first drops the candidate pool from 320 chunks to that
        # track's 10, which ranking alone cannot do.
        async for session in get_session():
            retriever = PgVectorRetriever(session)

            filters = await detect_track_filter(retriever, question) or {}
            section = detect_section_filter(question)
            if section:
                filters["section"] = section

            results = await retriever.search_hybrid(
                query_vec, question, top_k=top_k, filters=filters or None
            )

            # The filters are a ranking aid, not a quota. A track and section
            # together only ever match a handful of chunks -- "Cyber Security"
            # plus "Certifications" is two in the whole store -- so scoping
            # alone returns far fewer than top_k. Widen in steps until there
            # are enough: drop the section first, keeping the track, then drop
            # the filters entirely. Earlier, more precisely scoped results keep
            # their position at the front; later passes only top up the tail.
            if len(results) < top_k:
                widened = [f for f in ({"track": filters["track"]} if "track" in filters else None, None)
                           if f != filters]
                for fallback in widened:
                    if len(results) >= top_k:
                        break
                    logger.info(
                        "Only %d chunk(s) under %s; widening to %s",
                        len(results),
                        filters or "no filter",
                        fallback or "no filter",
                    )
                    seen = {r.chunk_id for r in results}
                    extra = await retriever.search_hybrid(
                        query_vec, question, top_k=top_k, filters=fallback
                    )
                    results += [r for r in extra if r.chunk_id not in seen][: top_k - len(results)]

        if not results:
            return ""

        return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)

    async def _invoke_agent(self, content: str, session_id: str) -> str:
        try:
            response = await self._agent.ainvoke(
                {"messages": [{"role": "user", "content": content}]},
                config={"configurable": {"thread_id": session_id}},
            )
        except Exception:
            logger.exception("Agent invocation failed for session %s", session_id)
            return _TOOL_CALL_FAILED_MESSAGE

        return response["messages"][-1].content

    async def answer(self, question: str, session_id: str) -> str:
        history = self._history[session_id]
        needs = self.needs_retrieval(question)

        context = ""
        search_query = question
        if needs:
            search_query = rewrite_query(question, list(history))
            context = await self.retrieve_context(search_query)

        logger.debug(
            "RAG gate=%s search_query=%r context_len=%d",
            needs,
            search_query,
            len(context),
        )

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        answer = await self._invoke_agent(content, session_id)
        history.append(("user", question))
        history.append(("assistant", answer))
        return answer

    async def answer_mail(
        self,
        question: str,
        session_id: str,
        *,
        sender_email: str,
        subject: str,
    ) -> str:
        """Answer one incoming email using pgvector context and the mail flow prompt."""
        history = self._history[session_id]
        search_query = rewrite_query(question, list(history))
        context = await self.retrieve_context(search_query)

        kb_context = context if context.strip() else _NO_KB_CONTEXT
        logger.info(
            "Mail session %s: retrieved %d chars of KB context (query=%r)",
            session_id,
            len(context),
            search_query,
        )

        mail_prompt = MAIL_SERVICE_FLOW_PROMPT.format(
            sender_email=sender_email,
            subject=subject or "(no subject)",
            message=question,
            knowledge_base_context=kb_context,
        )

        answer = await self._invoke_agent(mail_prompt, session_id)
        history.append(("user", question))
        history.append(("assistant", answer))
        return answer
