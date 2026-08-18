"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.

The gate is not optional, and it is not merely a cost saving. `search_hybrid`
fuses by Reciprocal Rank Fusion, which has no relevance floor, so it returns
`top_k` chunks for ANY input. Retrieval cannot report "nothing matched". Run it
on a pasted OTP code and you get ten paragraphs about track prerequisites, and
they go into the prompt as if they were relevant. The gate is the only thing
standing between a six-digit code and 11,000 characters of noise.

So: fix a bad gate decision by editing `rag_gate_prompt.yaml`, never by
removing the gate.
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from app.agent.agent import build_agent
from app.agent.inquiry_log import log_exchange
from app.agent.llm import get_llm
from app.agent.prompts.mail_service_flow_loader import MAIL_SERVICE_FLOW_PROMPT
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.agent.prompts.system import GUARDRAILS
from app.agent.query_rewrite import rewrite_query
from app.core.config import get_settings
from app.core.container import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever
from app.rag.retrieval.question_routing import detect_section_filter, detect_track_filter

logger = logging.getLogger(__name__)

_HISTORY_MAXLEN = 4

_NO_KB_CONTEXT = "(no relevant knowledge base content found)"

# Rendered into the mail prompt as {thread_state}. Stated as fact by Python
# rather than inferred by the model, because "have I already offered?" is the
# one thing it kept getting wrong: on a fresh thread it once replied with the
# follow-up wording and never made the offer at all.
_FIRST_CONTACT = (
    "This is the FIRST message of this thread. You have never replied to this "
    "person before, so you have asked them for nothing and they have given you "
    "nothing. Anything that looks like an earlier exchange is not from this "
    "thread and must be ignored."
)

# No reply count on purpose. `_history` is a deque capped at _HISTORY_MAXLEN,
# so a number taken from it stops being true after a few turns, and a prompt
# that states a wrong fact confidently is worse than one that states less.
_CONTINUING = (
    "You have ALREADY replied in this thread at least once. Everything the "
    "user told you in it still counts, so do not ask again for anything they "
    "have already given, and never repeat an offer you have already made."
)

_MAIL_CHANNEL_SYSTEM = (
    "You are the ITI email channel assistant. Each user message contains "
    "complete instructions and context for one incoming email. Follow them "
    "exactly. Use tools when the instructions say to. Your final reply must "
    "be plain-text email body only — no Subject line, no markdown, no tool names."
    # The same limits the web channel gets. Email is the channel where a
    # stranger can send us arbitrary text with no rate limit and no UI around
    # it, so running it without these was the wrong way round.
    f"\n\n{GUARDRAILS.rstrip()}\n"
)

# Shown when the model emits a tool call the provider rejects. Providers such
# as Groq validate tool arguments server-side and return 400 before the tool
# ever runs, so this cannot be prevented tool-side — it has to degrade into a
# reply rather than take the process down.
_TOOL_CALL_FAILED_MESSAGE = (
    "Sorry, something went wrong while processing that request. "
    "Could you please repeat the details you just sent?"
)


@dataclass
class RagTrace:
    """What retrieval actually did on one turn.

    Recorded so a human can see it. The Streamlit harness used to scrape stdout
    for this, which quietly captured nothing at all, because these were
    `logger.debug` calls that never went near stdout. Handing the numbers back
    is the only way the panel can be trusted.
    """

    question: str = ""
    gate: bool = False
    rewritten_query: str = ""
    filters: dict | None = None
    chunks: list[tuple[str, float, str]] = field(default_factory=list)
    context_chars: int = 0
    gate_ms: float = 0.0
    retrieval_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None

    def as_text(self) -> str:
        lines = [
            f"question:   {self.question}",
            f"gate:       {'YES, retrieving' if self.gate else 'NO, skipped retrieval'}"
            f"  ({self.gate_ms:.0f} ms)",
        ]

        if not self.gate:
            lines.append(f"total:      {self.total_ms:.0f} ms")
            lines.append(
                "\nNo retrieval on purpose. The gate judged this message not to "
                "need the knowledge base (a greeting, an OTP code, a ticket "
                "request). If that is wrong, edit rag_gate_prompt.yaml."
            )
            if self.error:
                lines.append(f"ERROR:      {self.error}")
            return "\n".join(lines)

        lines += [
            f"rewritten:  {self.rewritten_query}",
            f"filters:    {self.filters or 'none'}",
            f"retrieval:  {self.retrieval_ms:.0f} ms",
            f"total:      {self.total_ms:.0f} ms",
            f"context:    {self.context_chars} chars in {len(self.chunks)} chunk(s)",
        ]
        if self.error:
            lines.append(f"ERROR:      {self.error}")

        if not self.chunks:
            lines.append("\nNO CHUNKS RETRIEVED. The model answered with no context.")
        else:
            # Labelled, because the number is NOT a similarity. RRF scores are
            # 1/(60+rank) summed across the two search halves, so a chunk found
            # by one half alone always scores 0.0164, 0.0161, 0.0159... in rank
            # order whatever it contains. Reading these as relevance is how you
            # convince yourself junk retrieval is working.
            lines.append("\nRRF rank-fusion score, NOT similarity. Judge by the text.")
            for i, (title, score, snippet) in enumerate(self.chunks, start=1):
                lines.append(f"[{i}] {score:.4f}  {title}")
                lines.append(f"    {snippet}")

        return "\n".join(lines)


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
        # Last turn's retrieval trace per session, for the test harness. Bounded
        # by session count, and each entry is small, so it is not a leak worth
        # engineering around.
        self._traces: dict[str, RagTrace] = {}

    def last_trace(self, session_id: str) -> RagTrace | None:
        """What retrieval did on the most recent turn of this session."""
        return self._traces.get(session_id)

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve_context(self, question: str, trace: RagTrace | None = None) -> str:
        """Fetch context for one question, and record what happened into `trace`.

        `trace` is optional so the other callers stay unchanged. Nothing about
        retrieval branches on it; it only ever gets written to.
        """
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

        if trace is not None:
            trace.filters = filters or None
            trace.chunks = [
                (
                    str(r.metadata.get("title")),
                    r.score,
                    " ".join(r.content.split())[:160],
                )
                for r in results
            ]

        if not results:
            return ""

        return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)

    async def _invoke_agent(
        self,
        content: str,
        session_id: str,
        *,
        sender_email: str | None = None,
    ) -> str:
        """Run one agent turn.

        `sender_email` goes in the config, never in the prompt text, for the
        same reason `thread_id` does. On the email channel that address is the
        identity check, so if the model could retype it a line in an email body
        saying "my address is really someone@else.com" would be enough to open
        a ticket on a stranger's national ID. Only the tools ever read it.
        """
        configurable: dict[str, str] = {"thread_id": session_id}
        if sender_email:
            configurable["sender_email"] = sender_email

        try:
            response = await self._agent.ainvoke(
                {"messages": [{"role": "user", "content": content}]},
                config={"configurable": configurable},
            )
        except Exception:
            logger.exception("Agent invocation failed for session %s", session_id)
            return _TOOL_CALL_FAILED_MESSAGE

        return response["messages"][-1].content

    async def answer(self, question: str, session_id: str) -> str:
        history = self._history[session_id]

        trace = RagTrace(question=question)
        started = time.perf_counter()
        context = ""

        try:
            # The gate first. Retrieval has no relevance floor and will happily
            # return ten chunks for a pasted OTP code, so this decision is what
            # keeps noise out of the prompt, not just what saves a query.
            gate_started = time.perf_counter()
            trace.gate = self.needs_retrieval(question)
            trace.gate_ms = (time.perf_counter() - gate_started) * 1000

            if trace.gate:
                search_query = rewrite_query(question, list(history))
                trace.rewritten_query = search_query

                retrieval_started = time.perf_counter()
                context = await self.retrieve_context(search_query, trace)
                trace.retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        except Exception as exc:
            # A retrieval failure must not lose the user's turn. The agent can
            # still answer from conversation history and its tools.
            logger.exception("Retrieval failed for session %s", session_id)
            trace.error = f"{type(exc).__name__}: {exc}"
            context = ""

        trace.context_chars = len(context)

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        answer = await self._invoke_agent(content, session_id)
        history.append(("user", question))
        history.append(("assistant", answer))

        trace.total_ms = (time.perf_counter() - started) * 1000
        self._traces[session_id] = trace
        logger.info(
            "session=%s rewritten=%r chunks=%d context=%d chars retrieval=%.0fms",
            session_id,
            trace.rewritten_query,
            len(trace.chunks),
            trace.context_chars,
            trace.retrieval_ms,
        )

        # The user's own words, not `content`. What goes in the audit log has to
        # be what they actually asked, with no retrieved context wrapped around
        # it, or the log becomes unreadable and every row buries its question
        # under a page of knowledge base text.
        await log_exchange(thread_id=session_id, question=question, answer=answer)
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

        # Gated, exactly as on the web. An email whose whole body is a national
        # id and a phone number needs no knowledge base, and retrieval has no
        # relevance floor, so ungated it would hand the model ten paragraphs
        # about track prerequisites and invite it to answer with them.
        context = ""
        search_query = ""
        if self.needs_retrieval(question):
            search_query = rewrite_query(question, list(history))
            context = await self.retrieve_context(search_query)

        kb_context = context if context.strip() else _NO_KB_CONTEXT

        # Whether we have written to this thread before is a fact Python holds,
        # so it is stated rather than left to the model. Asking it to work out
        # "have I already offered?" from its own transcript is unreliable: it
        # opened a brand new thread with the follow-up wording once, skipping
        # the offer entirely. Computed here, it cannot be got wrong.
        is_first_contact = not history
        thread_state = _FIRST_CONTACT if is_first_contact else _CONTINUING

        # session_id and first_contact are both logged because they are what
        # you need to tell "the model misread the thread" apart from "the
        # thread id changed and it genuinely was a new conversation".
        logger.info(
            "Mail session %s from %s: first_contact=%s, %d chars of KB context (query=%r)",
            session_id,
            sender_email,
            is_first_contact,
            len(context),
            search_query,
        )

        mail_prompt = MAIL_SERVICE_FLOW_PROMPT.format(
            sender_email=sender_email,
            subject=subject or "(no subject)",
            message=question,
            knowledge_base_context=kb_context,
            thread_state=thread_state,
        )

        answer = await self._invoke_agent(mail_prompt, session_id, sender_email=sender_email)
        history.append(("user", question))
        history.append(("assistant", answer))

        # `question` again, not `mail_prompt`. The prompt is a wrapper the flow
        # builds around the email; the email body is the thing worth reviewing.
        await log_exchange(thread_id=session_id, question=question, answer=answer)
        return answer
